"""The request layer against real files: EPUB packages, a real ffmpeg-built M4B,
an isolated config/delivery root, and the real (read-only) Apple Books library."""

import json
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import pytest
from PIL import Image

from src import audiobook_request as req
from src.audiobook_library_test import make_epub
from src.books_delivery import audiobook_assets, find_delivered_asset, sha256_file


def make_config(root: Path) -> Path:
    for name in ("productions", "delivery", "library"):
        (root / name).mkdir(parents=True, exist_ok=True)
    config = root / "config.toml"
    config.write_text(
        "[audiobook]\n"
        f'productions_root = "{root / "productions"}"\n'
        f'delivery_root = "{root / "delivery"}"\n'
        f'library_search_root = "{root / "library"}"\n',
        encoding="utf-8",
    )
    return config


def make_m4b(dest: Path, seconds: int = 75, cover: bool = True) -> Path:
    art = dest.with_suffix(".jpg")
    Image.new("RGB", (400, 400), (40, 70, 120)).save(art)
    chapters = dest.with_suffix(".meta")
    chapters.write_text(
        ";FFMETADATA1\ntitle=Test Book\nartist=Test Author\n"
        f"[CHAPTER]\nTIMEBASE=1/1000\nSTART=0\nEND={seconds * 500}\ntitle=One\n"
        f"[CHAPTER]\nTIMEBASE=1/1000\nSTART={seconds * 500}\nEND={seconds * 1000}\ntitle=Two\n",
        encoding="utf-8",
    )
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"sine=frequency=330:duration={seconds}", "-i", str(chapters)]
    if cover:
        cmd += ["-i", str(art), "-map", "0:a", "-map", "2:v", "-c:v", "mjpeg", "-disposition:v", "attached_pic"]
    else:
        cmd += ["-map", "0:a"]
    cmd += ["-map_metadata", "1", "-c:a", "aac", "-b:a", "32k", str(dest)]
    subprocess.run(cmd, check=True, timeout=120)
    return dest


def test_settings_require_every_configured_root() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        config = make_config(Path(tmp))
        assert set(req.settings(config)) == {"productions_root", "delivery_root", "library_search_root"}
        (Path(tmp) / "library").rmdir()
        with pytest.raises(ValueError, match="library_search_root"):
            req.settings(config)
        config.write_text('[audiobook]\nproductions_root = "/tmp"\n', encoding="utf-8")
        with pytest.raises(ValueError, match="delivery_root is not configured"):
            req.settings(config)


def test_request_is_idempotent_and_keyed_by_work() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        config = make_config(root)
        make_epub(root / "library" / "Anne McCaffrey - Dragonsong.epub", "Dragonsong", "McCaffrey Anne")
        make_epub(root / "library" / "Anne McCaffrey - Dragonsinger.epub", "Dragonsinger", "McCaffrey Anne")
        first = req.request("Dragonsong", "Anne McCaffrey", start=False, config_path=config)
        assert first["status"] == "accepted"
        job = first["job"]
        assert job["state"] == "queued"
        assert job["author"] == "Anne McCaffrey"  # the request's spelling of the metadata's "McCaffrey Anne"
        assert job["publication"].endswith("Dragonsong - Anne McCaffrey")
        again = req.request("dragonsong", None, start=False, config_path=config)
        assert again["job"]["job_id"] == job["job_id"] and again["job"]["requested"] == job["requested"]
        assert len(req.status(config_path=config)) == 1

        sequel = req.request("Dragonsinger", "Anne McCaffrey", after="Dragonsong", start=False, config_path=config)
        assert sequel["job"]["series_parent_job"] == job["job_id"]
        orphan = req.request("Dragonsinger", None, after="Nonexistent Book", start=False, config_path=config)
        assert orphan["status"] == "series_parent_unresolved"

        # the same work from different bytes is never silently mixed into the job
        make_epub(root / "library" / "Anne McCaffrey - Dragonsong.epub", "Dragonsong", "McCaffrey Anne", {"OEBPS/x.txt": "new"})
        with pytest.raises(ValueError, match="different source"):
            req.request("Dragonsong", "Anne McCaffrey", start=False, config_path=config)
        assert req.request("Unknown Title", None, start=False, config_path=config)["status"] == "not_found"


def test_display_author_and_publication_name() -> None:
    assert req.display_author("Anne McCaffrey", ["McCaffrey Anne"]) == "Anne McCaffrey"
    assert req.display_author("Somebody Else", ["McCaffrey Anne"]) == "McCaffrey Anne"
    assert req.display_author(None, ["Jane Roe"]) == "Jane Roe"
    assert req.publication_name("What: If?", "A/B") == "What If - AB"


def test_bind_request_fails_closed_on_a_different_source_or_parent() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        project = Path(tmp) / "project"
        source = Path(tmp) / "book.epub"
        req.bind_request(project, source, "a" * 64, None)
        assert req.bind_request(project, source, "a" * 64, None)["source_sha256"] == "a" * 64
        with pytest.raises(ValueError, match="source_sha256"):
            req.bind_request(project, source, "b" * 64, None)
        with pytest.raises(ValueError, match="series_parent"):
            req.bind_request(project, source, "a" * 64, Path(tmp) / "parent")


def test_probe_and_publish_a_real_m4b() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        m4b = make_m4b(Path(tmp) / "book.m4b")
        probe = req.probe_m4b(m4b)
        assert probe["chapters"] == 2 and probe["cover"] and probe["title"] == "Test Book" and probe["duration_seconds"] >= 74
        bare = make_m4b(Path(tmp) / "bare.m4b", cover=False)
        with pytest.raises(ValueError, match="no embedded cover"):
            req.probe_m4b(bare)
        cover = Path(tmp) / "book.jpg"
        folder = Path(tmp) / "delivery" / "Test Book - Test Author"
        published = req.publish(m4b, cover, folder)
        target = folder / "Test Book - Test Author.m4b"
        assert published[target.name]["sha256"] == sha256_file(m4b) == sha256_file(target)
        stamp = target.stat().st_mtime_ns
        req.publish(m4b, cover, folder)  # identical bytes are not rewritten
        assert target.stat().st_mtime_ns == stamp
        assert not list(folder.glob(".*"))
        original_bytes = target.read_bytes()
        replacement = make_m4b(Path(tmp) / "replacement.m4b", seconds=62)
        with pytest.raises(ValueError, match="refusing to replace different publication bytes"):
            req.publish(replacement, cover, folder)
        assert target.read_bytes() == original_bytes


def test_books_window() -> None:
    assert req.books_window_open(datetime(2026, 11, 24, 2, 0)) is True
    assert req.books_window_open(datetime(2026, 11, 24, 4, 59)) is True
    assert req.books_window_open(datetime(2026, 11, 24, 5, 0)) is False
    assert req.books_window_open(datetime(2026, 11, 24, 13, 0)) is False


def test_existing_books_audiobook_is_found_by_its_bytes() -> None:
    # read-only check against the machine's real Apple Books library
    assets = audiobook_assets()
    assert assets, "the Apple Books library on this machine has no audiobooks to verify against"
    asset = assets[0]
    stored = Path(asset["path"])
    files = sorted(stored.glob("*.m4b")) if stored.is_dir() else [stored]
    found = find_delivered_asset(files[0])
    assert found is not None and found["asset_id"] == asset["asset_id"]
    with tempfile.TemporaryDirectory() as tmp:
        assert find_delivered_asset(make_m4b(Path(tmp) / "never-imported.m4b", seconds=61)) is None


def test_existing_receipt_requires_matching_bytes() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        m4b = make_m4b(folder / "book.m4b")
        assert req.existing_receipt(folder, m4b) is None
        (folder / req.RECEIPT_NAME).write_text(json.dumps({"m4b_sha256": "0" * 64}), encoding="utf-8")
        assert req.existing_receipt(folder, m4b) is None


# ##################################################################
# test the series contract is recorded and published
# The registry is the durable series/character record Darren asked for. It is
# only written when a job names its series, so the request must carry that
# contract through to the worker instead of leaving it unreachable.
def test_request_records_series_contract_and_publishes_registry() -> None:
    from src.series_voices import (
        latest_series_version,
        load_series_registry,
        registry_root,
    )

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        config = make_config(root)
        make_epub(root / "library" / "Anne McCaffrey - Dragonsong.epub", "Dragonsong", "McCaffrey Anne")
        result = req.request(
            "Dragonsong",
            "Anne McCaffrey",
            start=False,
            config_path=config,
            series="Harper Hall of Pern",
            series_required_characters=["Menolly"],
        )
        job = result["job"]
        assert job["series"] == "Harper Hall of Pern"
        assert job["series_required_characters"] == ["Menolly"]

        # idempotent re-request keeps the recorded contract and never re-points it
        again = req.request("Dragonsong", "Anne McCaffrey", start=False, config_path=config)
        assert again["job"]["series"] == "Harper Hall of Pern"
        with pytest.raises(ValueError, match="already belongs to series"):
            req.request("Dragonsong", "Anne McCaffrey", start=False, config_path=config, series="Other Series")

        # a production with a narrator and Menolly publishes as series version 1
        project = Path(job["project"])
        project.mkdir(parents=True, exist_ok=True)
        (project / "characters.json").write_text(json.dumps({"narrator": {"name": "Narrator"}, "menolly": {"name": "Menolly"}}), encoding="utf-8")
        (project / "voices.json").write_text(
            json.dumps(
                {
                    "narrator": {"description": "A warm British narrator."},
                    "menolly": {"description": "A bright teenage girl from the sea holds."},
                }
            ),
            encoding="utf-8",
        )
        (project / "breeze_voices.json").write_text("{}", encoding="utf-8")
        from src.series_voices import publish_series

        entry = publish_series(
            Path(req.settings(config)["delivery_root"]),
            job["series"],
            project,
            character_names={"narrator": "Narrator", "menolly": "Menolly"},
            required_characters=job["series_required_characters"],
        )
        assert entry["version"] == 1
        assert "menolly" in entry["required_characters"]
        assert (registry_root(Path(req.settings(config)["delivery_root"])) / "series_registry.json").is_file()
        version, latest = latest_series_version(Path(req.settings(config)["delivery_root"]), "Harper Hall of Pern")
        assert version == 1 and latest["production"] == str(project.resolve())
        assert load_series_registry(Path(req.settings(config)["delivery_root"]))["format"] == "series-registry-v1"


# ##################################################################
# test a transient read failure does not kill the worker
# The jobs directory lives on the delivery share, where a lookup can fail
# transiently while the record is present. An absent job must still fail closed,
# so the retry is bounded and the error type is preserved.
def test_load_job_retries_a_transient_lookup_then_fails_closed() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        config = make_config(root)
        make_epub(root / "library" / "Anne McCaffrey - Dragonsong.epub", "Dragonsong", "McCaffrey Anne")
        job = req.request("Dragonsong", "Anne McCaffrey", start=False, config_path=config)["job"]
        settings = req.settings(config)
        path = req.job_path(settings, job["job_id"])

        # a present record is returned normally
        assert req.load_job(settings, job["job_id"])["job_id"] == job["job_id"]

        # a genuinely absent job still fails closed with the documented error
        with pytest.raises(FileNotFoundError, match="no audiobook job"):
            req.load_job(settings, "work-" + "0" * 16)
        with pytest.raises(FileNotFoundError, match="no audiobook job"):
            req.load_job(settings, "work-" + "1" * 16, attempts=1)

        # one transient miss is absorbed, and the real record is returned
        real_read = req.read_json
        calls = {"n": 0}

        def flaky(target: Path) -> dict:
            calls["n"] += 1
            if calls["n"] == 1:
                raise FileNotFoundError(str(target))
            return real_read(target)

        req.read_json = flaky
        try:
            recovered = req.load_job(settings, job["job_id"])
        finally:
            req.read_json = real_read
        assert recovered["job_id"] == path.stem
        assert calls["n"] == 2

        # a share timeout is retried, and if it persists it surfaces as itself,
        # never disguised as a missing job
        timeouts = {"n": 0}

        def timing_out(target: Path) -> dict:
            timeouts["n"] += 1
            raise TimeoutError(60, "Operation timed out", str(target))

        req.read_json = timing_out
        try:
            with pytest.raises(TimeoutError):
                req.load_job(settings, job["job_id"], attempts=2)
        finally:
            req.read_json = real_read
        assert timeouts["n"] == 2


# ##################################################################
# test a series child outlives a share outage while awaiting its parent
# The child waits for the parent's entire render. A share outage longer than
# load_job's short retry once killed that wait; it must keep waiting through a
# bounded outage and still fail closed when the parent record stays absent.
def test_series_wait_survives_a_share_outage_then_fails_closed() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        config = make_config(root)
        make_epub(root / "library" / "Anne McCaffrey - Dragonsong.epub", "Dragonsong", "McCaffrey Anne")
        settings = req.settings(config)
        parent = req.request("Dragonsong", "Anne McCaffrey", start=False, config_path=config)["job"]
        project = root / "parent-project"
        project.mkdir()
        req.save_job(settings, parent, published=str(project), probe={"ok": True}, project=str(project))
        child = {"series_parent_job": parent["job_id"], "state": "waiting_for_series_parent"}
        parent_path = req.job_path(settings, parent["job_id"])

        real_read, wait, outage = req.read_json, req.WAIT_SECONDS, req.PARENT_OUTAGE_SECONDS
        calls = {"n": 0}

        def outage_then_back(target: Path) -> dict:
            if target == parent_path:
                calls["n"] += 1
                # the real outage mixes a missing record, an SMB timeout and a dropped host
                if calls["n"] <= 2:
                    raise FileNotFoundError(str(target))
                if calls["n"] <= 4:
                    raise TimeoutError(60, "Operation timed out", str(target))
                if calls["n"] <= 6:
                    raise OSError(64, "Host is down", str(target))
            return real_read(target)

        req.read_json, req.WAIT_SECONDS = outage_then_back, 0
        try:
            # six consecutive misses (beyond load_job's own retry) are ridden out
            assert req._await_series_parent(settings, child) == project.resolve()
            assert calls["n"] == 7
            # a parent record that stays absent past the outage bound fails closed
            req.PARENT_OUTAGE_SECONDS = 0
            gone = {**child, "series_parent_job": "work-" + "2" * 16}
            with pytest.raises(FileNotFoundError, match="no audiobook job"):
                req._await_series_parent(settings, gone)
        finally:
            req.read_json, req.WAIT_SECONDS, req.PARENT_OUTAGE_SECONDS = real_read, wait, outage


# ##################################################################
# test a contract recorded mid-render is honoured at publish time
# A render runs for hours. The series contract can be recorded on the job while
# it is producing, so publishing must re-read the job instead of trusting the
# copy the worker loaded when it started, or the registry never gets written.
def test_publish_reads_the_contract_recorded_during_the_render() -> None:
    import inspect

    source = inspect.getsource(req._work)
    publish_at = source.index("published = publish(")
    reload_at = source.index("load_job(config, job[\"job_id\"])")
    assert reload_at > publish_at, "the job must be re-read after publishing, before the series step"
    assert source.index('if job.get("series"):') > reload_at, "the series step must read the reloaded job"


# ##################################################################
# test job locks are local and a share write outage is ridden out
# The share kept a dead SMB session's flock and refused every later worker with
# EACCES, so locks must live on local disk where contention is a clean
# BlockingIOError. A job write must survive a short share outage but still fail
# loudly when the share stays down.
def test_job_locks_are_local_and_job_writes_ride_out_a_share_outage() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        config = make_config(root)
        make_epub(root / "library" / "Anne McCaffrey - Dragonsong.epub", "Dragonsong", "McCaffrey Anne")
        settings = req.settings(config)
        job = req.request("Dragonsong", "Anne McCaffrey", start=False, config_path=config)["job"]

        with req.job_lock(settings, job["job_id"], worker=True):
            assert (root / "productions" / ".audiobook-locks" / f"{job['job_id']}.worker.lock").is_file()
            assert not list((root / "delivery").rglob("*.worker.lock"))
            with pytest.raises(BlockingIOError), req.job_lock(settings, job["job_id"], worker=True):
                pass

        real_write, pause = req.write_json, req.SHARE_RETRY_SECONDS
        calls = {"n": 0}

        def outage(path: Path, data: dict) -> None:
            calls["n"] += 1
            if calls["n"] <= 2:
                raise TimeoutError(60, "Operation timed out", str(path))
            real_write(path, data)

        req.write_json, req.SHARE_RETRY_SECONDS = outage, 0
        try:
            saved = req.save_job(settings, job, state="producing")
            assert calls["n"] == 3 and req.load_job(settings, job["job_id"])["state"] == saved["state"] == "producing"

            def down(path: Path, data: dict) -> None:
                raise OSError(64, "Host is down", str(path))

            req.write_json = down
            with pytest.raises(OSError, match="Host is down"):
                req.save_job(settings, job, state="failed", attempts=3)
        finally:
            req.write_json, req.SHARE_RETRY_SECONDS = real_write, pause


# ##################################################################
# test the delivery step verifies what the pipeline actually assembled
# The producer's M4B is verified through the same call the worker makes, against
# the assembly manifest m4b_assemble writes itself. This runs after a multi-hour
# render, so it must accept a good book and refuse one whose recorded identity is
# not the requested work instead of trusting the manifest.
def test_verify_assembled_accepts_the_producers_own_m4b() -> None:
    import hashlib

    from src.audiobook_cover import COVER_NAME, cover_is_current, fingerprint
    from src.m4b_assemble import assemble_m4b

    with tempfile.TemporaryDirectory() as tmp:
        project = Path(tmp) / "Dragonsong"
        audio = project / "audio"
        audio.mkdir(parents=True)
        for name, seconds in (("00-intro.wav", 1.5), ("01-chapter_one.wav", 2.0)):
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error", "-f", "lavfi",
                    "-i", f"sine=frequency=440:duration={seconds}",
                    "-ar", "24000", "-ac", "1", str(audio / name),
                ],
                check=True,
                timeout=120,
            )
        cover = project / COVER_NAME
        Image.new("RGB", (1400, 1400), (30, 70, 120)).save(cover, format="JPEG", quality=92)
        binding = {"title": "Dragonsong", "author": "Anne McCaffrey", "seed": 7, "prompt": "p", "cover": COVER_NAME}
        for member, model, suffix in (
            ("source", "cover.jpeg", "JPEG"),
            ("source_square", "cover_source_square.png", "PNG"),
            ("art", "cover_art.png", "PNG"),
        ):
            Image.new("RGB", (512, 512), (30, 70, 120)).save(project / model, format=suffix)
            binding[member] = model
            binding[f"{member}_sha256"] = hashlib.sha256((project / model).read_bytes()).hexdigest()
        binding["fingerprint"] = fingerprint(
            title="Dragonsong",
            author="Anne McCaffrey",
            source_sha256=binding["source_sha256"],
            art_sha256=binding["art_sha256"],
            cover_sha256=hashlib.sha256(cover.read_bytes()).hexdigest(),
            seed=7,
            prompt="p",
        )
        (project / "audiobook_cover.json").write_text(json.dumps(binding), encoding="utf-8")
        assert cover_is_current(project, "Dragonsong", "Anne McCaffrey")

        # the production call: the assembly step writes its own manifest
        assemble_m4b(project, "Dragonsong", "Anne McCaffrey", require_generated_cover=True)

        probe = req.verify_assembled(project, "Dragonsong", "Anne McCaffrey")
        assert probe["ok"] is True
        assert probe["checks"]["cover_source_parity"]["detail"].startswith("embedded cover is byte-identical")
        assert probe["checks"]["artist_tag"]["ok"] is True

        # the manifest's own identity must never override the requested work
        with pytest.raises(ValueError, match="differs from the requested work"):
            req.verify_assembled(project, "Dragonsinger", "Anne McCaffrey")


def revision_delivered_fixture(tmp_path, title="Dragonsong"):
    """Create a real EPUB and request record, without starting a worker."""
    config = make_config(tmp_path)
    source = tmp_path / "library" / f"Anne McCaffrey - {title}.epub"
    make_epub(source, title, "McCaffrey Anne")
    result = req.request(title, "Anne McCaffrey", start=False, config_path=config)
    assert result["status"] == "accepted"
    settings = req.settings(config)
    job = req.load_job(settings, result["job"]["job_id"])
    project, publication = Path(job["project"]), Path(job["publication"])
    project.mkdir(parents=True)
    publication.mkdir(parents=True)
    (project / "characters.json").write_text('{"Menolly": "original"}\n')
    (publication / "original-notes.txt").write_bytes(b"original publication notes")
    job = req.save_job(settings, job, state="delivered")
    return config, settings, job


def revision_snapshot(path):
    return {str(p.relative_to(path)): p.read_bytes() for p in path.rglob("*") if p.is_file()}


def test_revision_is_idempotent_and_preserves_original(tmp_path):
    config, settings, original = revision_delivered_fixture(tmp_path)
    original_record = req.job_path(settings, original["job_id"]).read_bytes()
    project = Path(original["project"])
    publication = Path(original["publication"])
    project_before, publication_before = revision_snapshot(project), revision_snapshot(publication)
    source_before = Path(original["source"]).read_bytes()
    first = req.request_revision(original["job_id"], "corrected-cast", start=False, config_path=config)
    revision = first["job"]
    assert revision["job_id"] != original["job_id"]
    assert revision["revision_of"] == original["job_id"]
    assert revision["source_sha256"] == original["source_sha256"]
    assert revision["state"] == "queued"
    assert Path(revision["project"]).resolve() != project.resolve()
    assert Path(revision["publication"]).resolve() != publication.resolve()
    second = req.request_revision(original["job_id"], "corrected-cast", start=False, config_path=config)
    assert second["job"]["job_id"] == revision["job_id"]
    assert len([job for job in req.all_jobs(settings) if job.get("revision_of") == original["job_id"]]) == 1
    assert req.job_path(settings, original["job_id"]).read_bytes() == original_record
    assert revision_snapshot(project) == project_before
    assert revision_snapshot(publication) == publication_before
    assert Path(original["source"]).read_bytes() == source_before


def test_revision_rejects_changed_and_missing_source(tmp_path):
    config, settings, original = revision_delivered_fixture(tmp_path)
    source = Path(original["source"])
    source.write_bytes(source.read_bytes() + b"changed")
    with pytest.raises((ValueError, OSError)):
        req.request_revision(original["job_id"], "cast", start=False, config_path=config)
    assert len(req.all_jobs(settings)) == 1
    source.unlink()
    with pytest.raises((ValueError, OSError)):
        req.request_revision(original["job_id"], "cast", start=False, config_path=config)
    assert len(req.all_jobs(settings)) == 1


def test_revision_rejects_missing_or_mismatched_original_identity(tmp_path):
    config, settings, original = revision_delivered_fixture(tmp_path)
    path = req.job_path(settings, original["job_id"])
    path.write_text(json.dumps({**original, "job_id": "work-" + "f" * 16}))
    with pytest.raises(ValueError, match="identity"):
        req.request_revision(original["job_id"], "cast", start=False, config_path=config)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        req.request_revision(original["job_id"], "cast", start=False, config_path=config)
    assert not req.all_jobs(settings)


def test_revision_conflicting_options_and_distinct_keys(tmp_path):
    config, settings, original = revision_delivered_fixture(tmp_path)
    options = {"deliver": False, "narrator_voice": "deep male", "series_required_characters": ["Menolly"]}
    first = req.request_revision(original["job_id"], "cast", start=False, config_path=config, **options)["job"]
    record = req.job_path(settings, first["job_id"]).read_bytes()
    for changed in ({"deliver": True}, {"narrator_voice": "female"}, {"series_required_characters": ["Brekke"]}):
        with pytest.raises(ValueError, match="conflict"):
            req.request_revision(original["job_id"], "cast", start=False, config_path=config, **{**options, **changed})
        assert req.job_path(settings, first["job_id"]).read_bytes() == record
    other = req.request_revision(original["job_id"], "another-cast", start=False, config_path=config)["job"]
    assert other["job_id"] != first["job_id"]
    assert other["project"] != first["project"]
    assert other["publication"] != first["publication"]


def test_revision_parent_requires_delivery_and_rejects_cycles(tmp_path):
    config, settings, original = revision_delivered_fixture(tmp_path)
    parent = req.save_job(settings, {**original, "job_id": "work-" + "1" * 16, "title": "Parent"}, state="queued")
    with pytest.raises(ValueError, match="parent.*delivered"):
        req.request_revision(original["job_id"], "cast", after_job_id=parent["job_id"], start=False, config_path=config)
    parent = req.save_job(settings, parent, state="delivered", series_parent_job=parent["job_id"])
    with pytest.raises(ValueError, match="cycle"):
        req.request_revision(original["job_id"], "cast", after_job_id=parent["job_id"], start=False, config_path=config)
    parent = req.save_job(settings, parent, series_parent_job=None)
    revision = req.request_revision(original["job_id"], "cast", after_job_id=parent["job_id"], start=False, config_path=config)["job"]
    assert revision["series_parent_job"] == parent["job_id"]
    with pytest.raises(ValueError, match="conflict"):
        req.request_revision(original["job_id"], "cast", start=False, config_path=config)


def test_revision_refuses_existing_unowned_paths(tmp_path):
    import hashlib

    config, settings, original = revision_delivered_fixture(tmp_path)
    key = "cast"
    digest = hashlib.sha256(json.dumps([original["job_id"], key], ensure_ascii=False).encode()).hexdigest()[:16]
    revision_id = "work-" + digest
    project = settings["productions_root"] / f"revision-{revision_id}"
    publication = settings["delivery_root"] / f"{req.publication_name(original['title'], original['author'])} - {revision_id}"
    for path in (project, publication):
        path.mkdir()
        sentinel = path / "keep"
        sentinel.write_bytes(b"do not overwrite")
        with pytest.raises(ValueError, match="path"):
            req.request_revision(original["job_id"], key, start=False, config_path=config)
        assert sentinel.read_bytes() == b"do not overwrite"
        assert len(req.all_jobs(settings)) == 1
        sentinel.unlink()
        path.rmdir()


def test_revision_retry_revalidates_source_even_if_stat_is_unchanged(tmp_path):
    import os

    config, settings, original = revision_delivered_fixture(tmp_path)
    revision = req.request_revision(original["job_id"], "cast", start=False, config_path=config)["job"]
    record = req.job_path(settings, revision["job_id"]).read_bytes()
    source = Path(original["source"])
    before = source.stat()
    data = source.read_bytes()
    source.write_bytes(bytes([data[0] ^ 1]) + data[1:])
    os.utime(source, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert req.source_identity(source) == original["source_stat"]
    with pytest.raises(ValueError, match="source"):
        req.request_revision(original["job_id"], "cast", start=False, config_path=config)
    assert req.job_path(settings, revision["job_id"]).read_bytes() == record


def test_revision_rejects_missing_original_identity_fields(tmp_path):
    config, settings, original = revision_delivered_fixture(tmp_path)
    for field in ("title", "author", "source", "source_sha256", "project", "publication"):
        req.save_job(settings, {**original, field: ""})
        with pytest.raises(ValueError, match="identity"):
            req.request_revision(original["job_id"], "cast", start=False, config_path=config)
        assert len(req.all_jobs(settings)) == 1


def test_revision_rejects_corrupt_ancestor_identity(tmp_path):
    config, settings, original = revision_delivered_fixture(tmp_path)
    ancestor_id, parent_id = "work-" + "2" * 16, "work-" + "1" * 16
    req.write_json(req.job_path(settings, ancestor_id), {**original, "job_id": parent_id})
    req.save_job(settings, {**original, "job_id": parent_id, "series_parent_job": ancestor_id})
    with pytest.raises(ValueError, match="identity"):
        req.request_revision(original["job_id"], "cast", after_job_id=parent_id, start=False, config_path=config)


def test_revision_native_cli_and_original_title_lookup(tmp_path):
    config, settings, original = revision_delivered_fixture(tmp_path)
    result = subprocess.run(
        [sys.executable, "-m", "src.audiobook_request", "revision", original["job_id"],
         "--revision-key", "cli-cast", "--no-start", "--no-deliver", "--config", str(config)],
        cwd=req.ROOT, capture_output=True, text=True, check=True, timeout=20,
    )
    revision = json.loads(result.stdout)["job"]
    assert revision["revision_of"] == original["job_id"]
    assert revision["deliver"] is False
    assert not revision.get("worker_pid")
    assert req.load_job(settings, revision["job_id"])["state"] == "queued"
    lookup = req.request("Dragonsong", "Anne McCaffrey", start=False, config_path=config)
    assert lookup["job"]["job_id"] == original["job_id"]


def test_revision_inherits_required_cast_unless_explicitly_overridden(tmp_path):
    config, settings, original = revision_delivered_fixture(tmp_path)
    original = req.save_job(settings, original, series_required_characters=["Menolly"])
    inherited = req.request_revision(original["job_id"], "inherited", start=False, config_path=config)["job"]
    assert inherited["series_required_characters"] == ["Menolly"]
    repeated = req.request_revision(original["job_id"], "inherited", start=False, config_path=config)["job"]
    assert repeated["job_id"] == inherited["job_id"]
    empty = req.request_revision(
        original["job_id"], "empty", series_required_characters=[], start=False, config_path=config,
    )["job"]
    assert empty["series_required_characters"] == []
    with pytest.raises(ValueError, match="conflict"):
        req.request_revision(original["job_id"], "inherited", series_required_characters=[], start=False, config_path=config)


@pytest.mark.parametrize(
    ("state", "deliver", "alive", "needed"),
    [
        ("queued", True, False, True),
        ("producing", True, False, True),
        ("failed", True, False, True),
        ("published", True, False, True),
        ("published", False, False, False),
        ("delivered", True, False, False),
        ("queued", True, True, False),
        ("producing", True, True, False),
    ],
)
def test_worker_resume_eligibility(state, deliver, alive, needed):
    job = {"state": state, "deliver": deliver, "worker_pid": 123, "worker_start_claimed": True}
    assert req.worker_needed(job, alive=alive) is needed


# ##################################################################
# beamer rollout: trusted source classification + per-book eligibility at the real entry point
def test_beamer_eligible_refused_outside_library_root() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        config = make_config(root)
        outside = root / "elsewhere"
        outside.mkdir()
        epub = outside / "Some Book.epub"
        epub.write_bytes(b"epub-bytes")
        assert req._trusted_beamer_source(req.settings(config), epub) is False


def test_trusted_beamer_source_accepts_library_books() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        config = make_config(root)
        book = root / "library" / "Author" / "Book.epub"
        book.parent.mkdir(parents=True)
        book.write_bytes(b"epub-bytes")
        assert req._trusted_beamer_source(req.settings(config), book) is True
        assert req._trusted_beamer_source(req.settings(config), root / "elsewhere" / "x.epub") is False


def test_existing_job_cannot_gain_beamer_eligibility() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        config = make_config(root)
        make_epub(root / "library" / "Test Author - Test Book.epub", "Test Book", "Test Author")
        first = req.request("Test Book", "Test Author", start=False, config_path=config)
        assert first["status"] == "accepted"
        with pytest.raises(ValueError, match="cannot be added to an existing production"):
            req.request("Test Book", "Test Author", start=False, config_path=config, beamer_eligible=True)


# ##################################################################
# prepare ahead: a sequel's text work overlaps its parent's narration
def ahead_pair(root: Path, monkeypatch, *, parent_steps=req.PARENT_TEXT_STEPS, enabled=True):
    from src import tts_engine
    from src.state import mark_step_complete

    monkeypatch.setattr(tts_engine, "engine_name", lambda: "breeze")
    monkeypatch.setattr(req, "WAIT_SECONDS", 0.01)
    config = make_config(root)
    if enabled:
        config.write_text(config.read_text() + "prepare_ahead = true\n")
    make_epub(root / "library" / "Anne McCaffrey - Dragonsong.epub", "Dragonsong", "McCaffrey Anne")
    make_epub(root / "library" / "Anne McCaffrey - Dragonsinger.epub", "Dragonsinger", "McCaffrey Anne")
    settings = req.settings(config)
    parent = req.request("Dragonsong", "Anne McCaffrey", start=False, config_path=config)["job"]
    child = req.request("Dragonsinger", "Anne McCaffrey", "Dragonsong", start=False, config_path=config)["job"]
    parent = req.save_job(settings, parent, state="producing")
    project = Path(parent["project"])
    project.mkdir(parents=True, exist_ok=True)
    for name in ("characters.json", "voices.json", "breeze_voices.json"):
        (project / name).write_text("{}", encoding="utf-8")
    for step in parent_steps:
        mark_step_complete(project, step)
    return config, settings, parent, child


def publish_parent(settings, parent) -> None:
    req.save_job(settings, parent, state="delivered", published={"m4b": "x"}, probe={"ok": True})


def test_sequel_text_is_prepared_while_parent_narrates_but_waits_to_render(tmp_path, monkeypatch) -> None:
    from src import pipeline

    config, settings, parent, child = ahead_pair(tmp_path, monkeypatch)
    events = []

    def prepare(source, project, **_):
        assert req.load_job(settings, parent["job_id"])["state"] == "producing"  # genuine overlap
        events.append("prepare")
        publish_parent(settings, parent)

    def render(source, project, **_):
        assert req.load_job(settings, parent["job_id"])["state"] == "delivered"  # order preserved
        events.append("render")
        raise RuntimeError("stop after the order is proven")

    monkeypatch.setattr(pipeline, "prepare_audiobook", prepare)
    monkeypatch.setattr(pipeline, "run_audiobook_pipeline", render)
    for _ in range(2):  # the second worker is a restart: preparation is not repeated once the parent is done
        with pytest.raises(RuntimeError, match="order is proven"):
            req._work(settings, req.load_job(settings, child["job_id"]), config)
    assert events == ["prepare", "render", "render"]
    record = req.read_json(Path(child["project"]) / req.PREPARED_NAME)
    assert record["finished"] and "error" not in record


@pytest.mark.parametrize("steps", [(), ("characters",), ("characters", "voices_desc", "voices_clone")])
def test_sequel_is_not_prepared_before_parent_text_is_final(tmp_path, monkeypatch, steps) -> None:
    config, settings, parent, child = ahead_pair(tmp_path, monkeypatch, parent_steps=steps)
    assert req._prepare_ahead(settings, child, parent, config) is False
    assert not (Path(child["project"]) / req.PREPARED_NAME).exists()


def test_only_one_book_is_prepared_at_a_time(tmp_path, monkeypatch) -> None:
    import fcntl

    config, settings, parent, child = ahead_pair(tmp_path, monkeypatch)
    slot = req.locks_dir(settings) / ".prepare-ahead.lock"
    slot.parent.mkdir(parents=True, exist_ok=True)
    with slot.open("ab") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        assert req._prepare_ahead(settings, child, parent, config) is False


def test_prepare_ahead_is_off_by_default_and_strictly_boolean(tmp_path, monkeypatch) -> None:
    from src import pipeline

    config, settings, parent, child = ahead_pair(tmp_path, monkeypatch, enabled=False)
    assert req.prepare_ahead_enabled(config) is False
    monkeypatch.setattr(pipeline, "prepare_audiobook", lambda *a, **k: pytest.fail("prepared while disabled"))
    monkeypatch.setattr(pipeline, "run_audiobook_pipeline", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("rendered")))
    publish_parent(settings, parent)
    with pytest.raises(RuntimeError, match="rendered"):
        req._work(settings, child, config)
    config.write_text(config.read_text() + 'prepare_ahead = "yes"\n')
    with pytest.raises(TypeError, match="true or false"):
        req.prepare_ahead_enabled(config)


@pytest.mark.parametrize("failure", [RuntimeError("LLM host is down"), SystemExit("pipeline already running")])
def test_failed_preparation_is_recorded_and_never_kills_the_waiting_worker(tmp_path, monkeypatch, failure) -> None:
    from src import pipeline

    config, settings, parent, child = ahead_pair(tmp_path, monkeypatch)

    def prepare(*_, **__):
        publish_parent(settings, parent)
        raise failure

    monkeypatch.setattr(pipeline, "prepare_audiobook", prepare)
    monkeypatch.setattr(pipeline, "run_audiobook_pipeline", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("rendered")))
    with pytest.raises(RuntimeError, match="rendered"):
        req._work(settings, child, config)
    assert str(failure) in req.read_json(Path(child["project"]) / req.PREPARED_NAME)["error"]


def test_parent_recast_after_preparation_fails_closed(tmp_path, monkeypatch) -> None:
    from src import pipeline

    config, settings, parent, child = ahead_pair(tmp_path, monkeypatch)

    def prepare(*_, **__):
        (Path(parent["project"]) / "voices.json").write_text('{"menolly": {}}')
        publish_parent(settings, parent)

    monkeypatch.setattr(pipeline, "prepare_audiobook", prepare)
    monkeypatch.setattr(pipeline, "run_audiobook_pipeline", lambda *a, **k: pytest.fail("rendered a stale cast"))
    with pytest.raises(ValueError, match="changed its cast"):
        req._work(settings, child, config)


def test_sequel_evidence_in_the_shared_bio_never_changes_the_parents_casting(tmp_path) -> None:
    from src.series_bio import record_book, stated_voice_map
    from src.series_voices import set_series_parent

    parent, child = tmp_path / "book-1", tmp_path / "book-2"
    parent.mkdir()
    for name in ("voices.json", "breeze_voices.json"):
        (parent / name).write_text("{}")
    set_series_parent(child, parent)

    def cast(quote: str) -> dict:
        return {"menolly": {"name": "Menolly", "voice_evidence": [{"chapter": "01-one", "quote": quote, "kind": "speaking_voice"}]}}

    record_book(parent, cast("a soft voice"))
    silent = {"menolly": {"name": "Menolly"}}
    before = stated_voice_map(parent, cast("a soft voice")), stated_voice_map(parent, silent)
    assert before[0]["menolly"][0]["quote"] == "a soft voice"
    record_book(child, cast("a harsh voice"))
    assert stated_voice_map(child, silent)["menolly"][0]["quote"] == "a harsh voice"
    assert (stated_voice_map(parent, cast("a soft voice")), stated_voice_map(parent, silent)) == before
