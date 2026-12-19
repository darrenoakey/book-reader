"""Idempotent, asynchronous assistant audiobook requests.

``./run audiobook request "Title" [--author A] [--after "Earlier Title"]``
returns at once with a job record; a detached worker resolves nothing new and
produces, verifies and delivers in the background. Repeating a request returns
the same job (and revives a dead worker), never a second production or a
second Apple Books import.

A job is keyed by the WORK it narrates (normalized title + first author from
the EPUB's own metadata), stored atomically as ``jobs/<work_id>.json`` under
``[audiobook] delivery_root``. A job can adopt a live render, verify and
publish its result, copy it into private iCloud Drive, then wait for the
02:00–05:00 local window before importing into Apple Books on this Mac.
Publication, the local iCloud Files copy, and the verified Books library row
are distinct facts; none claims remote upload or iPhone visibility.

``--after`` names a prior requested book. The sequel waits for its verified
publication, then reuses recorded identities and byte-identical voice clips.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
from collections.abc import Callable
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from src.audiobook_library import (
    author_key,
    load_index,
    resolve_book,
    title_key,
    tokens,
)
from src.books_delivery import deliver_to_books, find_delivered_asset, sha256_file
from src.media_tools import child_path, ffprobe

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "local" / "config.toml"
REQUEST_NAME = "request.json"
RECEIPT_NAME = "delivery_receipt.json"
QUIET_HOURS = range(2, 5)
WAIT_SECONDS = 60
PARENT_OUTAGE_SECONDS = 30 * 60
SHARE_RETRY_SECONDS = 1.0
TERMINAL = ("delivered", "published", "failed")
PREPARED_NAME = "prepared_ahead.json"
# what a sequel's text preparation reads from its parent, and the parent steps
# after which those files are final and the parent no longer needs the LLM host
PARENT_CAST_FILES = ("characters.json", "voices.json")
PARENT_TEXT_STEPS = ("characters", "voices_desc", "voices_clone", "scripts")
MILESTONES = ("extract", "characters", "voices_desc", "voices_clone", "scripts", "audio", "m4b")


# ##################################################################
# settings
# every location is explicit configuration; a missing or unmounted root fails closed
def settings(path: Path = CONFIG_PATH) -> dict[str, Path]:
    with path.open("rb") as stream:
        section = tomllib.load(stream).get("audiobook", {})
    resolved = {}
    for key in ("productions_root", "delivery_root", "library_search_root"):
        value = section.get(key)
        if not value:
            raise ValueError(f"[audiobook] {key} is not configured in {path}")
        root = Path(value).expanduser()
        if not root.is_dir():
            raise ValueError(f"configured {key} {root} does not exist or is not mounted")
        resolved[key] = root
    if len({root.resolve() for root in resolved.values()}) != len(resolved):
        raise ValueError("audiobook production, delivery and source roots must differ")
    if section.get("icloud_audiobooks_root"):
        resolved["icloud_audiobooks_root"] = Path(section["icloud_audiobooks_root"]).expanduser()
    return resolved


# ##################################################################
# atomic json
def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    partial = Path(temporary)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(data, stream, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def now() -> str:
    return datetime.now(UTC).isoformat()


# ##################################################################
# names
def project_slug(source: Path) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", source.stem).strip("_")


def display_author(requested: str | None, metadata_authors: list[str]) -> str:
    """The request's spelling when it names the same person as the metadata
    ("Anne McCaffrey" for an EPUB tagged "McCaffrey Anne"), else the metadata."""
    first = metadata_authors[0] if metadata_authors else ""
    if requested and (not first or sorted(tokens(requested)) == sorted(tokens(first))):
        return requested.strip()
    return first or (requested or "Unknown Author").strip()


def publication_name(title: str, author: str) -> str:
    return re.sub(r'[\\/:*?"<>|]+', "", f"{title} - {author}").strip()


# ##################################################################
# job store
def jobs_dir(config: dict[str, Path]) -> Path:
    return config["delivery_root"] / "jobs"


def locks_dir(config: dict[str, Path]) -> Path:
    # locks only coordinate processes on this Mac, so they live on local disk:
    # an SMB share can keep a dead session's lock and refuse every later worker
    return config["productions_root"] / ".audiobook-locks"


def job_path(config: dict[str, Path], job_id: str) -> Path:
    if not re.fullmatch(r"work-[0-9a-f]{16}", job_id):
        raise ValueError(f"not a job id: {job_id!r}")
    return jobs_dir(config) / f"{job_id}.json"


@contextmanager
def job_lock(config: dict[str, Path], job_id: str, *, worker: bool = False):
    path = locks_dir(config) / job_path(config, job_id).with_suffix(".worker.lock" if worker else ".request.lock").name
    path.parent.mkdir(parents=True, exist_ok=True)
    # Lock files are never unlinked: contenders must acquire the same inode.
    with path.open("ab") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | (fcntl.LOCK_NB if worker else 0))
        yield


def load_job(config: dict[str, Path], job_id: str, *, attempts: int = 4) -> dict:
    path = job_path(config, job_id)
    # The jobs directory lives on the delivery share, where a read can fail
    # transiently (a stale negative lookup or a re-exported mount) while the
    # record is present. Retry a bounded number of times so one flaky lookup
    # cannot kill a worker that waits hours for its series parent; a genuinely
    # absent job still fails closed on the last attempt.
    last: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            job = read_json(path)
        except OSError as error:
            # a timed-out or dropped SMB session surfaces as other OSErrors
            # (ETIMEDOUT, EHOSTDOWN); retry those too, but re-raise them as-is
            # so only a genuinely missing record reads as "no audiobook job"
            last = error
            if attempt < attempts:
                time.sleep(0.5 * attempt)
                continue
            if isinstance(error, FileNotFoundError):
                raise FileNotFoundError(f"no audiobook job {job_id}") from error
            raise
        if job.get("job_id") != job_id:
            raise ValueError(f"job record {path.name} has a different identity")
        return job
    raise FileNotFoundError(f"no audiobook job {job_id}") from last


def save_job(config: dict[str, Path], job: dict, *, attempts: int = 6, **changes) -> dict:
    job = {**job, **changes, "updated": now()}
    # the record lives on the delivery share; ride out a short outage (about a
    # minute in total) rather than kill an hours-long worker, then fail loudly
    for attempt in range(1, attempts + 1):
        try:
            write_json(job_path(config, job["job_id"]), job)
            return job
        except OSError:
            if attempt == attempts:
                raise
            time.sleep(min(2 ** (attempt - 1), 30) * SHARE_RETRY_SECONDS)
    return job


def all_jobs(config: dict[str, Path]) -> list[dict]:
    return [load_job(config, path.stem) for path in sorted(jobs_dir(config).glob("work-*.json"))]


def worker_alive(job: dict) -> bool:
    pid = job.get("worker_pid")
    if not pid or job.get("worker_host") != os.uname().nodename:
        return False
    return live_pid(pid, f"src.audiobook_request work {job['job_id']}")


def worker_needed(job: dict, *, alive: bool) -> bool:
    done = job["state"] == "delivered" or (job["state"] == "published" and not job.get("deliver", True))
    return not done and not alive


def live_pid(pid: int | str, command: str | None = None) -> bool:
    try:
        pid = int(pid)
        if pid <= 1:
            return False
        os.kill(pid, 0)
    except (ProcessLookupError, ValueError):
        return False
    except PermissionError:
        return command is None
    if command is None:
        return True
    ps = subprocess.run(["ps", "-p", str(pid), "-o", "command="], check=False, capture_output=True, text=True, timeout=5)
    return ps.returncode == 0 and command in ps.stdout


# ##################################################################
# resolve a request to one work
def resolve_request(config: dict[str, Path], title: str, author: str | None) -> dict:
    index = load_index(config["library_search_root"], config["delivery_root"])
    found = resolve_book(title, author, index)
    if found["status"] == "not_found":
        # a stale index must not hide a newly added book
        found = resolve_book(title, author, load_index(config["library_search_root"], config["delivery_root"], refresh=True))
    return found


# ##################################################################
# narrator choice
# An explicit request override is validated here so an unsupported voice fails
# at request time instead of after an expensive render.
def narrator_voice_choice(value: str | None) -> str | None:
    if value is None:
        return None
    from src.narrator_voice import normalize

    return normalize(value)


def _record_narrator_choice(project: Path, job: dict) -> None:
    """Persist the job's narrator choice beside the production.

    The project file is the durable record every later step (and any re-run)
    reads, so the narrator cannot drift between the voices step and assembly.
    """
    from src import narrator_voice

    choice = job.get("narrator_voice") or narrator_voice.series_override(project) or narrator_voice.configured_default()
    path = project / narrator_voice.PROJECT_FILE
    text = narrator_voice.normalize(choice)
    if path.is_file() and path.read_text(encoding="utf-8").strip() == text:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")


# pin narrator stock voice
# The Kokoro stock narrator (Kore) is decided once at admission, exactly like the
# attribution engine, and recorded in narrator_stock_voice.txt: the file the
# synthesis choke point already treats as authoritative. Before this, nothing
# wrote that file, so a project without one silently cloned the narrator on
# Breeze and narrated a whole book in the wrong voice with no failure.
def _record_narrator_stock_voice(
    project: Path, job: dict, config_path: Path | None = None
) -> None:
    from src import narrator_stock

    if narrator_stock.pinned(project) is not None:
        return  # an admitted production keeps the narrator it was admitted with
    voice = narrator_stock.resolve_for_admission(
        job.get("narrator_stock_voice"), config_path
    )
    if voice is not None:
        narrator_stock.pin(project, voice)


def _record_attribution_mode(project: Path, job: dict, config_path: Path | None = None) -> None:
    """Pin the attribution engine at admission beside the production.

    An admitted job keeps its mode forever: a later config flip never reroutes an active or
    resumed render. Beamer applies only when THIS job was admitted with the explicit
    per-production beamer_eligible acknowledgement; anything else fails closed or keeps the
    legacy engine, so no existing book's text can be rerouted to the external route.
    """
    from src import attribution_mode

    if attribution_mode.pinned(project) is not None:
        return
    attribution_mode.pin(
        project, attribution_mode.resolve_for_admission(bool(job.get("beamer_eligible")), config_path)
    )


# ##################################################################
# request
# create (or return) the job for one book and make sure a worker owns it
def _trusted_beamer_source(config: dict[str, Path], source: Path) -> bool:
    """Trusted source classification for external attribution.

    Beamer sends chapter text to an external route, so eligibility is honored only for
    sources inside the configured library search root — Darren's own lawful library. A
    source anywhere else (downloads, temp dirs, unmanaged paths) is refused even when the
    caller passes beamer_eligible, keeping unpublished/private material off the route.
    """
    try:
        resolved = source.resolve()
        root = config["library_search_root"].resolve()
    except OSError:
        return False
    return resolved.is_relative_to(root)


def request(
    title: str,
    author: str | None = None,
    after: str | None = None,
    deliver: bool = True,
    start: bool = True,
    config_path: Path = CONFIG_PATH,
    series: str | None = None,
    series_required_characters: list[str] | None = None,
    narrator_voice: str | None = None,
    beamer_eligible: bool = False,
) -> dict:
    config = settings(config_path)
    existing = exact_job(config, title, author)
    found = None if existing else resolve_request(config, title, author)
    if found is not None and found["status"] != "resolved":
        return found
    work_id = existing["job_id"] if existing else found["work_id"]
    parent_id = None
    if after:
        parent = exact_job(config, after, author)
        if parent is None:
            parent_found = resolve_request(config, after, author)
            if parent_found["status"] != "resolved":
                return {"status": "series_parent_unresolved", "after": after, "resolution": parent_found}
            if not job_path(config, parent_found["work_id"]).is_file():
                return {"status": "series_parent_not_requested", "after": after, "job_id": parent_found["work_id"]}
            parent = load_job(config, parent_found["work_id"])
        parent_id = parent["job_id"]
        if parent_id == work_id:
            raise ValueError("an audiobook cannot be its own series parent")
    with job_lock(config, work_id):
        path = job_path(config, work_id)
        if path.is_file():
            job = load_job(config, work_id)
            if found is not None and job["source_sha256"] != found["source_sha256"]:
                raise ValueError(f"job {work_id} is bound to a different source edition")
            source = Path(job["source"])
            if source.is_file() and job["state"] not in ("delivered", "published"):
                identity = source_identity(source)
                if identity != job.get("source_stat"):
                    if sha256_file(source) != job["source_sha256"]:
                        raise ValueError(f"job {work_id} is bound to a different source edition")
                    job = save_job(config, job, source_stat=identity)
            if parent_id is not None and job.get("series_parent_job") != parent_id:
                raise ValueError(f"job {work_id} already has series parent {job.get('series_parent_job')}")
            if narrator_voice is not None and job.get("narrator_voice") != narrator_voice_choice(narrator_voice):
                raise ValueError(
                    f"job {work_id} was requested with narrator voice {job.get('narrator_voice')!r}; "
                    "a recast needs a new job rather than mixing narrators in one production"
                )
            if beamer_eligible and not job.get("beamer_eligible"):
                raise ValueError(
                    f"job {work_id} was admitted without beamer_eligible; "
                    "external attribution cannot be added to an existing production"
                )
            if series is not None:
                if job.get("series") not in (None, series):
                    raise ValueError(f"job {work_id} already belongs to series {job.get('series')!r}")
                changes = {}
                if job.get("series") is None:
                    changes["series"] = series
                if series_required_characters and not job.get("series_required_characters"):
                    changes["series_required_characters"] = list(series_required_characters)
                if changes:
                    job = save_job(config, job, **changes)
        else:
            source = Path(found["source"])
            if beamer_eligible and not _trusted_beamer_source(config, source):
                raise ValueError(
                    f"beamer_eligible refused: source {source} is outside the configured "
                    "library root; external attribution is limited to the owner's library"
                )
            book_author = display_author(author, found["authors"])
            job = save_job(
                config,
                {
                    "job_id": work_id,
                    "title": found["title"],
                    "author": book_author,
                    "source": str(source),
                    "source_sha256": found["source_sha256"],
                    "source_stat": source_identity(source),
                    "series_parent_job": parent_id,
                    "series": series,
                    "series_required_characters": list(series_required_characters or []),
                    "deliver": deliver,
                    "beamer_eligible": bool(beamer_eligible),
                    "narrator_voice": (
                        narrator_voice_choice(narrator_voice) if narrator_voice is not None else None
                    ),
                    "project": str(config["productions_root"] / project_slug(source)),
                    "publication": str(config["delivery_root"] / publication_name(found["title"], book_author)),
                    "state": "queued",
                    "requested": now(),
                },
            )
        if start and worker_needed(job, alive=worker_alive(job)):
            job = spawn_worker(config, job, config_path)
    return {"status": "accepted", "job": job_status(job)}


def request_revision(
    original_job_id: str,
    revision_key: str,
    *,
    after_job_id: str | None = None,
    narrator_voice: str = "newsreader",
    deliver: bool = True,
    start: bool = True,
    config_path: Path = CONFIG_PATH,
    series_required_characters: list[str] | None = None,
) -> dict:
    """Create a separately named, immutable revision of a delivered work."""
    config = settings(config_path)
    job_path(config, original_job_id)  # validate before hashing
    if not isinstance(revision_key, str) or not revision_key.strip():
        raise ValueError("revision key must be nonempty")
    digest = hashlib.sha256(json.dumps([original_job_id, revision_key], ensure_ascii=False).encode()).hexdigest()[:16]
    work_id = f"work-{digest}"
    if work_id == original_job_id:
        raise ValueError("revision identity collides with original")
    voice = narrator_voice_choice(narrator_voice)
    if voice is None:
        raise ValueError("revision narrator voice is required")
    with job_lock(config, work_id):
        original = load_job(config, original_job_id)
        if (
            original.get("state") not in ("delivered", "published")
            or worker_alive(original)
            or (original.get("worker_pid") and original.get("worker_host") != os.uname().nodename)
        ):
            raise ValueError("original job must be idle and delivered or published")
        for field in ("title", "author", "source", "source_sha256", "project", "publication"):
            if not isinstance(original.get(field), str) or not original[field].strip():
                raise ValueError(f"original job missing identity field {field}")
        if not re.fullmatch(r"[0-9a-f]{64}", original["source_sha256"]):
            raise ValueError("original source identity is invalid")
        source = Path(original["source"])
        if not source.is_file() or sha256_file(source) != original["source_sha256"]:
            raise ValueError("original source is missing or does not match its identity")
        if pipeline_pid(Path(original["project"])) is not None:
            raise ValueError("original production is not idle")
        seen = {work_id}
        parent_id = after_job_id
        while parent_id is not None:
            if parent_id in seen:
                raise ValueError("series parent ancestry cycle")
            seen.add(parent_id)
            parent = load_job(config, parent_id)
            if parent_id == after_job_id and parent.get("state") != "delivered":
                raise ValueError("series parent must be delivered")
            parent_id = parent.get("series_parent_job")
        project = config["productions_root"] / f"revision-{work_id}"
        publication = config["delivery_root"] / f"{publication_name(original['title'], original['author'])} - {work_id}"
        # Resolving catches symlink escapes and aliases before any worker can write.
        for target, root in ((project, config["productions_root"]), (publication, config["delivery_root"])):
            if not target.resolve().is_relative_to(root.resolve()) or target.resolve() == root.resolve():
                raise ValueError("unsafe revision path")
        protected = [Path(original["project"]), Path(original["publication"]), source]
        for target in (project.resolve(), publication.resolve()):
            for path in protected:
                resolved = path.resolve()
                if target == resolved or target.is_relative_to(resolved) or resolved.is_relative_to(target):
                    raise ValueError("revision path overlaps original assets")
        contract = {
            "job_id": work_id, "revision_of": original_job_id, "revision_key": revision_key,
            "title": original["title"], "author": original["author"], "source": str(source),
            "source_sha256": original["source_sha256"], "series_parent_job": after_job_id,
            "series": original.get("series"),
            "series_required_characters": list(
                original.get("series_required_characters") or []
                if series_required_characters is None else series_required_characters
            ),
            "deliver": deliver, "narrator_voice": voice,
            "project": str(project), "publication": str(publication),
        }
        path = job_path(config, work_id)
        if path.exists():
            job = load_job(config, work_id)
            if any(key not in job or job[key] != value for key, value in contract.items()):
                raise ValueError("existing revision conflicts with requested contract")
        else:
            if project.exists() or publication.exists():
                raise ValueError("revision paths already exist without a matching job")
            for other in all_jobs(config):
                for field in ("project", "publication", "source"):
                    if not other.get(field):
                        continue
                    existing = Path(other[field]).resolve()
                    for target in (project.resolve(), publication.resolve()):
                        if target == existing or target.is_relative_to(existing) or existing.is_relative_to(target):
                            raise ValueError("revision path overlaps another job's assets")
            job = save_job(config, {**contract, "source_stat": source_identity(source), "state": "queued", "requested": now()})
        if start and worker_needed(job, alive=worker_alive(job)):
            job = spawn_worker(config, job, config_path)
    return {"status": "accepted", "job": job_status(job)}


def source_identity(path: Path) -> list[int]:
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns]


def exact_job(config: dict[str, Path], title: str, author: str | None) -> dict | None:
    matches = [
        job for job in all_jobs(config)
        if not job.get("revision_of") and title_key(job["title"]) == title_key(title)
        and (author is None or author_key(job["author"]) == author_key(author))
    ]
    return matches[0] if len(matches) == 1 and author is not None else None


# ##################################################################
# spawn worker
# a detached process that outlives the requesting assistant turn
def spawn_worker(config: dict[str, Path], job: dict, config_path: Path = CONFIG_PATH) -> dict:
    project = Path(job["project"])
    project.mkdir(parents=True, exist_ok=True)
    log = project / "audiobook-worker.log"
    with log.open("ab") as stream:
        process = subprocess.Popen(
            [sys.executable, "-u", "-m", "src.audiobook_request", "work", job["job_id"], "--config", str(config_path.resolve())],
            cwd=ROOT,
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env={**os.environ, "PATH": child_path()},
        )
    state = "queued" if job["state"] == "failed" else job["state"]
    return save_job(config, job, worker_pid=process.pid, worker_host=os.uname().nodename, worker_log=str(log), state=state, error=None)


# ##################################################################
# bind request
# the project directory produces exactly one source file
def bind_request(project: Path, source: Path, source_sha256: str, series_parent: Path | None) -> dict:
    record = {"source": str(source), "source_sha256": source_sha256, "series_parent": str(series_parent) if series_parent else None}
    path = project / REQUEST_NAME
    if path.is_file():
        existing = read_json(path)
        for key in ("source_sha256", "series_parent"):
            if existing.get(key) != record[key]:
                raise ValueError(f"{project.name} is bound to a different {key} ({existing.get(key)}); refusing to mix productions")
        return existing
    project.mkdir(parents=True, exist_ok=True)
    write_json(path, {**record, "requested": now()})
    return record


# ##################################################################
# probe m4b
# real ffprobe evidence that the audiobook is complete and well-formed
def probe_m4b(m4b: Path) -> dict:
    result = subprocess.run(
        [ffprobe(), "-v", "error", "-print_format", "json", "-show_format", "-show_streams", "-show_chapters", str(m4b)],
        check=True, capture_output=True, text=True, timeout=120,
    )
    info = json.loads(result.stdout)
    streams = info.get("streams", [])
    audio = [s for s in streams if s.get("codec_type") == "audio"]
    cover = [s for s in streams if (s.get("disposition") or {}).get("attached_pic") == 1]
    duration = float(info.get("format", {}).get("duration") or 0)
    chapters = info.get("chapters", [])
    tags = info.get("format", {}).get("tags") or {}
    problems = []
    if not audio:
        problems.append("no audio stream")
    if duration < 60:
        problems.append(f"duration {duration:.0f}s")
    if not chapters:
        problems.append("no chapters")
    if not cover:
        problems.append("no embedded cover")
    if not tags.get("title"):
        problems.append("no title tag")
    if problems:
        raise ValueError(f"{m4b.name} failed verification: {', '.join(problems)}")
    return {
        "duration_seconds": round(duration, 1),
        "chapters": len(chapters),
        "title": tags.get("title"),
        "artist": tags.get("artist"),
        "cover": True,
    }


# ##################################################################
# publish
# copy the verified M4B and its cover into the delivery folder, sha-checked
def verify_assembled(project: Path, title: str, author: str) -> dict:
    """Verify one produced M4B against the assembly the pipeline itself recorded.

    ``m4b_assemble`` writes the assembly manifest, so this reads that record and
    hands the verifier the JOB's title and author: the manifest is a mutable file
    and is never trusted to name the book. The generated cover is passed
    explicitly so byte-identical cover parity is owed on the exact art the
    assembly embedded.
    """
    from src.audiobook_cover import COVER_NAME
    from src.audiobook_verify import load_manifest, verify_audiobook
    from src.m4b_assemble import AUDIOBOOK_ASSEMBLY_NAME

    project = Path(project)
    manifest = project / AUDIOBOOK_ASSEMBLY_NAME
    _, recorded = load_manifest(manifest)
    if (recorded.get("title"), recorded.get("author")) != (title, author):
        raise ValueError("assembly title or author differs from the requested work")
    report = verify_audiobook(
        project / f"{project.name}.m4b",
        manifest,
        title=title,
        author=author,
        cover=project / COVER_NAME,
    )
    report.raise_for_status()
    return report.as_dict()


def publish(m4b: Path, cover: Path, folder: Path) -> dict:
    folder.mkdir(parents=True, exist_ok=True)
    published = {}
    for source, name in ((m4b, f"{folder.name}.m4b"), (cover, "cover.jpg")):
        target = folder / name
        digest = sha256_file(source)
        if not (target.is_file() and sha256_file(target) == digest):
            if target.exists() or target.is_symlink():
                raise ValueError(f"refusing to replace different publication bytes at {target}")
            fd, temporary = tempfile.mkstemp(prefix=f".{name}.", dir=folder)
            os.close(fd)
            partial = Path(temporary)
            try:
                shutil.copyfile(source, partial)
                if sha256_file(partial) != digest:
                    raise ValueError(f"published copy of {source.name} does not match its source bytes")
                partial.replace(target)
            finally:
                partial.unlink(missing_ok=True)
        published[name] = {"path": str(target), "sha256": digest, "bytes": target.stat().st_size}
    return published


# ##################################################################
# books window

def books_window_open(moment: datetime | None = None) -> bool:
    moment = moment or datetime.now()
    return moment.hour in QUIET_HOURS


# ##################################################################
# existing receipt
# a prior receipt still backed by the same bytes in Books, else None
def existing_receipt(publication: Path, m4b: Path) -> dict | None:
    path = publication / RECEIPT_NAME
    if not path.is_file() or not m4b.is_file():
        return None
    receipt = read_json(path)
    if receipt.get("m4b_sha256") != sha256_file(m4b):
        return None
    asset = find_delivered_asset(m4b)
    if asset is None or asset["asset_id"] != receipt.get("books", {}).get("asset_id"):
        return None
    cloud = receipt.get("icloud_files", {})
    cloud_file = cloud.get("path")
    if not cloud_file or not Path(cloud_file).is_file() or sha256_file(Path(cloud_file)) != asset["sha256"]:
        return None
    return receipt


# ##################################################################
# work
# the detached worker: wait for series parent, produce, publish, deliver
def work(job_id: str, config_path: Path = CONFIG_PATH) -> dict:
    config = settings(config_path)
    try:
        with job_lock(config, job_id, worker=True):
            with job_lock(config, job_id):
                job = load_job(config, job_id)
                job = save_job(config, job, worker_pid=os.getpid(), worker_host=os.uname().nodename)
            try:
                return _work(config, job, config_path)
            except BaseException as error:
                # recording the failure needs the same share that may have just
                # failed; never let that mask the original error, which still raises
                try:
                    save_job(config, load_job(config, job_id), state="failed", error=f"{type(error).__name__}: {error}")
                except OSError:
                    pass
                raise
    except BlockingIOError:
        if worker_alive(load_job(config, job_id)):
            return load_job(config, job_id)
        raise


def _work(config: dict[str, Path], job: dict, config_path: Path | None = None) -> dict:
    project, publication = Path(job["project"]), Path(job["publication"])
    source = Path(job["source"])
    published_m4b = publication / f"{publication.name}.m4b"
    receipt = existing_receipt(publication, published_m4b)
    if receipt is not None:
        if receipt.get("job_id") != job["job_id"] or receipt.get("source_sha256") != job["source_sha256"]:
            raise ValueError(f"publication directory for {job['title']} contains a different work")
        return save_job(config, job, state="delivered", receipt=str(publication / RECEIPT_NAME), error=None)
    parent_project = None
    if job.get("series_parent_job"):
        ahead = prepare_ahead_enabled(config_path)
        parent_project = _await_series_parent(
            config, job, prepare=(lambda parent: _prepare_ahead(config, job, parent, config_path)) if ahead else None
        )
        _require_prepared_cast(project, parent_project)
    _bind_production(project, source, job, parent_project, config_path)
    if pipeline_pid(project) is not None:
        job = save_job(config, job, state="adopting_existing_render")
        _await_project_unlocked(project)
    job = save_job(config, job, state="producing")
    from src.pipeline import run_audiobook_pipeline

    m4b = run_audiobook_pipeline(
        source,
        project,
        display_author=job["author"],
        series_required_characters=job.get("series_required_characters"),
    )
    from src.audiobook_cover import COVER_NAME

    probe = verify_assembled(project, job["title"], job["author"])
    write_json(project / "audiobook_verification.json", probe)
    published = publish(m4b, project / COVER_NAME, publication)
    # A render can run for many hours, so a contract recorded on the job while it
    # was producing (its series and required characters) must be re-read here
    # rather than taken from the copy this worker loaded when it started.
    job = {**load_job(config, job["job_id"]), "worker_pid": job.get("worker_pid"), "worker_host": job.get("worker_host")}
    job = save_job(config, job, state="published", probe=probe, published=published)
    if job.get("series"):
        # a published series parent becomes the voice contract its sequels inherit
        from src.series_voices import publish_series

        characters = json.loads((project / "characters.json").read_text(encoding="utf-8"))
        series_entry = publish_series(
            config["delivery_root"],
            job["series"],
            project,
            character_names={cid: info.get("name", cid) for cid, info in characters.items() if isinstance(info, dict)},
            required_characters=job.get("series_required_characters"),
        )
        job = save_job(config, job, series_registry=series_entry)
    if not job.get("deliver", True):
        return job
    from src.books_delivery import copy_to_icloud_files, icloud_delivery_evidence

    cloud_root = config.get("icloud_audiobooks_root")
    if cloud_root is None:
        raise ValueError("[audiobook] icloud_audiobooks_root is required for private delivery")
    cloud = icloud_delivery_evidence(copy_to_icloud_files(published_m4b, cloud_root))
    job = save_job(config, job, state="icloud_files_copied", icloud_files=cloud)
    asset = find_delivered_asset(published_m4b)
    if asset is None:
        job = save_job(config, job, state="waiting_for_books_window")
        lock = locks_dir(config) / ".mac-books-import.lock"
        lock.parent.mkdir(parents=True, exist_ok=True)
        while asset is None:
            if books_window_open():
                with lock.open("ab") as guard:
                    fcntl.flock(guard, fcntl.LOCK_EX)
                    if books_window_open():
                        asset = deliver_to_books(published_m4b)
            if asset is None:
                time.sleep(WAIT_SECONDS)
    else:
        asset = {**asset, "imported_now": False}
    receipt = {
        "job_id": job["job_id"],
        "title": job["title"],
        "author": job["author"],
        "source": job["source"],
        "source_sha256": job["source_sha256"],
        "series_parent_job": job.get("series_parent_job"),
        "m4b": str(published_m4b),
        "m4b_sha256": asset["sha256"],
        "probe": probe,
        "published": published,
        "icloud_files": cloud,
        "books": {k: asset[k] for k in ("asset_id", "title", "stored_file", "bytes", "imported_now")},
        "verified": now(),
    }
    write_json(publication / RECEIPT_NAME, receipt)
    write_json(project / RECEIPT_NAME, receipt)
    return save_job(config, job, state="delivered", receipt=str(publication / RECEIPT_NAME), error=None)


def _await_project_unlocked(project: Path) -> None:
    # another live process (an earlier worker or a manual run) owns the project;
    # resume after it rather than fail or run two productions at once
    while pipeline_pid(project) is not None:
        time.sleep(WAIT_SECONDS)


def pipeline_pid(project: Path) -> int | None:
    try:
        pid = int((project / ".pipeline.lock").read_text().strip())
    except (FileNotFoundError, ValueError):
        return None
    return pid if live_pid(pid) else None


def _bind_production(
    project: Path, source: Path, job: dict, parent_project: Path | None, config_path: Path | None
) -> None:
    if sha256_file(source) != job["source_sha256"]:
        raise ValueError(f"{source} changed since it was requested")
    bind_request(project, source, job["source_sha256"], parent_project)
    if not (project / PREPARED_NAME).is_file():
        # preparation already described the narrator from the recorded choice
        _record_narrator_choice(project, job)
    _record_narrator_stock_voice(project, job, config_path)
    _record_attribution_mode(project, job, config_path)
    if parent_project is not None:
        from src.series_voices import set_series_parent
        from src.tts_engine import engine_name

        if engine_name() != "breeze":
            raise ValueError("series voice reuse requires the breeze TTS engine")
        set_series_parent(project, parent_project)


# ##################################################################
# prepare ahead
# While a series parent narrates on the speech host, its sequel's text work
# (extraction, cast, voice descriptions, scripts) runs on the LLM host. Off
# unless [audiobook] prepare_ahead = true. Synthesis, publication and delivery
# order are unchanged: the sequel still waits for its parent to publish.
def prepare_ahead_enabled(config_path: Path | None = None) -> bool:
    with (config_path or CONFIG_PATH).open("rb") as stream:
        value = tomllib.load(stream).get("audiobook", {}).get("prepare_ahead", False)
    if not isinstance(value, bool):
        raise TypeError("[audiobook] prepare_ahead must be true or false")
    return value


def _parent_cast(parent_project: Path) -> dict[str, str]:
    return {name: sha256_file(parent_project / name) for name in PARENT_CAST_FILES}


def _require_prepared_cast(project: Path, parent_project: Path) -> None:
    path = project / PREPARED_NAME
    if path.is_file() and read_json(path)["parent_cast"] != _parent_cast(parent_project):
        raise ValueError(
            f"{parent_project.name} changed its cast after {project.name} was prepared from it; "
            f"archive {project.name}'s text artifacts and {PREPARED_NAME} to prepare it again"
        )


def _prepare_ahead(config: dict[str, Path], job: dict, parent: dict, config_path: Path | None) -> bool:
    """Prepare this job's text if its parent is past its own; True once settled.

    One book at a time holds the slot. A failure is recorded and left for the
    normal run, which repeats only unfinished work and raises for real.
    """
    from src.pipeline import prepare_audiobook
    from src.state import is_step_complete

    parent_project = Path(parent["project"]).resolve()
    if parent.get("state") != "producing" or not all(is_step_complete(parent_project, s) for s in PARENT_TEXT_STEPS):
        return False
    slot = locks_dir(config) / ".prepare-ahead.lock"
    slot.parent.mkdir(parents=True, exist_ok=True)
    with slot.open("ab") as guard:
        try:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        project, source = Path(job["project"]), Path(job["source"])
        if pipeline_pid(project) is not None:
            return False
        record = {"parent": str(parent_project), "parent_cast": _parent_cast(parent_project), "started": now()}
        try:
            _require_prepared_cast(project, parent_project)
            _bind_production(project, source, job, parent_project, config_path)
            write_json(project / PREPARED_NAME, record)
            prepare_audiobook(
                source,
                project,
                display_author=job["author"],
                series_required_characters=job.get("series_required_characters"),
            )
        except (Exception, SystemExit) as error:  # noqa: BLE001 - recorded; the normal run raises it
            print(f"prepare ahead stopped: {type(error).__name__}: {error}", flush=True)
            if (project / PREPARED_NAME).is_file():
                write_json(
                    project / PREPARED_NAME,
                    {**read_json(project / PREPARED_NAME), "error": f"{type(error).__name__}: {error}", "stopped": now()},
                )
            return True
        write_json(project / PREPARED_NAME, {**record, "finished": now()})
    return True


def _await_series_parent(
    config: dict[str, Path], job: dict, prepare: Callable[[dict], bool] | None = None
) -> Path:
    # this wait spans the parent's whole render (many hours), so a share outage
    # (missing record, timeout, host down) longer than load_job's short retry
    # must not kill it; the record is polled until a continuous outage outlasts
    # PARENT_OUTAGE_SECONDS, then fails closed
    missing_since: float | None = None
    while True:
        try:
            parent = load_job(config, job["series_parent_job"], attempts=1)
        except OSError:
            missing_since = missing_since if missing_since is not None else time.monotonic()
            if time.monotonic() - missing_since >= PARENT_OUTAGE_SECONDS:
                raise
            time.sleep(WAIT_SECONDS)
            continue
        missing_since = None
        if parent.get("published") and parent.get("probe", {}).get("ok"):
            return Path(parent["project"]).resolve()
        if parent["state"] == "failed" and not worker_alive(parent):
            raise ValueError(f"series parent {parent['title']} did not publish: {parent.get('error')}")
        if job["state"] != "waiting_for_series_parent":
            try:
                job = save_job(config, job, state="waiting_for_series_parent")
            except OSError:
                pass  # a status write can wait for the share; the next poll retries it
        if prepare is not None and prepare(parent):
            prepare = None
            continue
        time.sleep(WAIT_SECONDS)


# ##################################################################
# status
def status(job_id: str | None = None, config_path: Path = CONFIG_PATH) -> list[dict]:
    config = settings(config_path)
    jobs = [load_job(config, job_id)] if job_id else all_jobs(config)
    return [job_status(job) for job in jobs]


def job_status(job: dict) -> dict:
    from src.state import is_step_complete

    project = Path(job["project"])
    pid = pipeline_pid(project)
    current = next((step for step in MILESTONES if not is_step_complete(project, step)), None)
    progress = {"pipeline_pid": pid, "next_pipeline_stage": current}
    if current == "audio" and (project / "audio").is_dir():
        progress["wav_segments_on_disk"] = len(list((project / "audio").rglob("*.wav")))
    return {**job, "worker_alive": worker_alive(job), "progress": progress}


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="audiobook")
    sub = parser.add_subparsers(dest="command", required=True)
    p_request = sub.add_parser("request", help="request an audiobook by title (returns at once)")
    p_request.add_argument("title")
    p_request.add_argument("--author")
    p_request.add_argument("--after", help="earlier book in the same series whose voices this one reuses")
    p_request.add_argument("--no-deliver", action="store_true", help="produce and publish only; no iCloud or Apple Books delivery")
    p_request.add_argument("--no-start", action="store_true", help="record the job without starting the worker")
    p_request.add_argument("--series", help="series this book belongs to; a published parent becomes its voice contract")
    p_request.add_argument(
        "--narrator-voice",
        help="explicit narrator voice for this book (default: the configured newsreader narrator)",
    )
    p_request.add_argument(
        "--series-required",
        action="append",
        default=None,
        help="character display name the series contract requires in every volume (repeatable)",
    )
    p_request.add_argument(
        "--beamer-eligible",
        action="store_true",
        help="attribute this book's dialogue with Beamer via the AgentD3 chat route "
        "(requires [beamer] enabled; source must be inside the configured library root)",
    )
    p_request.add_argument("--config", type=Path, default=CONFIG_PATH)
    p_revision = sub.add_parser("revision", help="create a separate revision of a delivered job")
    p_revision.add_argument("original_job_id")
    p_revision.add_argument("--revision-key", required=True)
    p_revision.add_argument("--after-job")
    p_revision.add_argument("--narrator-voice", default="newsreader")
    p_revision.add_argument("--no-deliver", action="store_true")
    p_revision.add_argument("--no-start", action="store_true")
    p_revision.add_argument("--series-required", action="append", default=None)
    p_revision.add_argument("--config", type=Path, default=CONFIG_PATH)
    p_status = sub.add_parser("status", help="show one job or all jobs")
    p_status.add_argument("job_id", nargs="?")
    p_work = sub.add_parser("work", help="(internal) run one job's detached worker")
    p_work.add_argument("job_id")
    p_work.add_argument("--config", type=Path, default=CONFIG_PATH)
    args = parser.parse_args(argv)
    if args.command == "request":
        result = request(
            args.title,
            args.author,
            args.after,
            deliver=not args.no_deliver,
            start=not args.no_start,
            series=args.series,
            series_required_characters=args.series_required,
            narrator_voice=args.narrator_voice,
            beamer_eligible=args.beamer_eligible,
            config_path=args.config,
        )
        print(json.dumps(result, indent=2))
        return 0 if result["status"] == "accepted" else 2
    if args.command == "revision":
        result = request_revision(
            args.original_job_id, args.revision_key, after_job_id=args.after_job,
            narrator_voice=args.narrator_voice, deliver=not args.no_deliver,
            start=not args.no_start, config_path=args.config,
            series_required_characters=args.series_required,
        )
        print(json.dumps(result, indent=2))
        return 0
    if args.command == "status":
        print(json.dumps(status(args.job_id), indent=2))
        return 0
    job = work(args.job_id, args.config)
    print(json.dumps(job, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))


__all__ = [
    "bind_request", "books_window_open", "display_author", "existing_receipt", "probe_m4b", "publication_name",
    "publish", "request", "request_revision", "settings", "status", "work",
]
