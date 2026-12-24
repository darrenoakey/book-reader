"""Narrator conformance: bring a production's narration onto its declared Kokoro stock voice.

Why this exists. Sidecars record display_text / synthesis_text / speaker /
lexicon_digest and nothing about the voice or engine, and Breeze and Kokoro
narrator WAVs are format-identical (24 kHz, mono, 16-bit). So after a book has
been narrated by the wrong engine, nothing on disk can tell which narrator a
line carries, and the caches that decide what to reuse (``line_job_cached``,
``_chapter_cache_current``) ignore the narrator entirely: a plain resume keeps
every wrong-narrator line and every already-published chapter.

This module makes the narrator identity an explicit, verifiable record:

* ``plan``       enumerate every narrator segment the render would produce
                 (the same ``plan_chapter`` the renderer uses, on the same
                 pronunciation snapshot) and record the sha256 of each narrator
                 WAV currently on disk.
* ``synthesize`` render every narrator segment with the stock voice through the
                 authorized Kokoro batch route into a SEPARATE staging tree,
                 never into the project's audio directory, and record each
                 resulting sha256 in the identity ledger.
* ``verify``     100% narrator identity: every narrator segment in the project
                 must carry a ledger sha256 that the Kokoro run produced. Any
                 narrator line whose sha256 is a pre-swap (Breeze) one is a
                 mixed narrator and refuses the conformance.
* ``apply``      the only step that writes to the project, and only with the
                 renderer gone and the pipeline lock free: swap the narrator
                 WAVs and sidecars, record the Kokoro narrator in the breeze
                 manifest (the synthesis choke point refuses a pin without it),
                 pin ``narrator_stock_voice.txt``, mark every chapter
                 ``.timeline.pending`` so the ordinary resume republishes each
                 one from its now-Kore lines, and remove the stale M4B. It then
                 runs that ordinary resume; nothing here reimplements chapter
                 assembly.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import sys
import time
from collections.abc import Callable
from pathlib import Path

LEDGER_NAME = "narrator_identity_ledger.json"
STAGING_NAME = "narrator-kore-staging"
NARRATOR = "narrator"


class ConformanceError(RuntimeError):
    """A refused conformance step; the message says exactly which invariant failed."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ##################################################################
# enumerate
# every narrator segment the renderer produces for this project, in chapter
# order, with the exact synthesis text and lexicon digest the renderer used
def work_dir(project: Path, work: Path | None) -> Path:
    """Where this tool writes: a caller-chosen tree, NEVER inside the live project.

    plan/synthesize/verify only read the project. Every artifact they produce
    (scratch plan tree, staged Kore WAVs, the identity ledger) lives under
    ``work`` so a running renderer's directory is never touched. ``apply`` is
    the sole project-writing step and runs only at the assembly boundary.
    """
    if work is None:
        raise ConformanceError(
            "--work is required: an isolated directory on a healthy volume (never the project)"
        )
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    return work


def enumerate_narrator(project: Path, scratch: Path) -> list[dict]:
    from src.audio_synth import plan_chapter
    from src.pronunciation import resolve_pronunciation
    from src.tts_engine import speaker_set

    project = Path(project)
    pronunciation = resolve_pronunciation(project)
    speakers = speaker_set(project)
    segments: list[dict] = []
    # plan_chapter mkdirs its line directory and may append to the recovery
    # ledger, so it runs against a scratch tree that mirrors the project's
    # scripts; the project itself is only ever read here
    if scratch.exists():
        shutil.rmtree(scratch)
    if scratch.exists():
        shutil.rmtree(scratch)
    (scratch / "audio").mkdir(parents=True)
    try:
        shutil.copytree(project / "script", scratch / "script")
        for sp in sorted((scratch / "script").glob("*.jsonl")):
            _, _, jobs, _ = plan_chapter(
                sp,
                scratch / "audio",
                project / "voices",
                speakers,
                pronunciation=pronunciation,
            )
            # in the scratch tree nothing is cached, so jobs == every segment
            for job in jobs:
                if job["speaker"] != NARRATOR:
                    continue
                segments.append(
                    {
                        "chapter": sp.stem,
                        "line": Path(job["output_path"]).name,
                        "display_text": job["display_text"],
                        "synthesis_text": job["text"],
                        "lexicon_digest": job["lexicon_digest"],
                    }
                )
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    if not segments:
        raise ConformanceError(f"no narrator segments in {project}")
    digests = {s["lexicon_digest"] for s in segments}
    if len(digests) != 1:
        raise ConformanceError(
            f"narrator segments span {len(digests)} lexicon digests; refusing a moving target"
        )
    return segments


# ##################################################################
# plan
# the identity ledger before any Kokoro work: what is on disk now, per narrator
# segment, keyed by the text the segment must speak
def build_plan(project: Path, work: Path) -> dict:
    project = Path(project)
    segments = enumerate_narrator(project, work / "plan-scratch")
    entries = []
    for s in segments:
        line_path = project / "audio" / f".lines_{s['chapter']}" / s["line"]
        sidecar = line_path.with_suffix(".json")
        on_disk: dict | None = None
        if line_path.is_file() and sidecar.is_file():
            bound = json.loads(sidecar.read_text(encoding="utf-8"))
            on_disk = {
                "sha256": _sha256(line_path),
                "bound_display_text": bound.get("display_text"),
                "bound_synthesis_text": bound.get("synthesis_text"),
                "bound_speaker": bound.get("speaker"),
            }
            # the plan is only valid if the disk sidecar agrees with the plan
            if (
                on_disk["bound_display_text"] != s["display_text"]
                or on_disk["bound_synthesis_text"] != s["synthesis_text"]
                or on_disk["bound_speaker"] != NARRATOR
            ):
                raise ConformanceError(
                    f"{line_path} on disk disagrees with the plan for the same position; "
                    f"the renderer and this plan are not looking at the same script/lexicon"
                )
        entries.append({**s, "on_disk": on_disk})
    plan = {
        "format": "narrator-conformance-plan-v1",
        "project": str(project),
        "lexicon_digest": segments[0]["lexicon_digest"],
        "segments": entries,
        "narrator_segments": len(entries),
        "rendered_narrator_segments": sum(1 for e in entries if e["on_disk"]),
        "built": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (Path(work) / LEDGER_NAME).write_text(json.dumps(plan, indent=1), encoding="utf-8")
    return plan


def load_plan(work: Path) -> dict:
    path = Path(work) / LEDGER_NAME
    if not path.is_file():
        raise ConformanceError(f"no {LEDGER_NAME} in {work}; run plan first")
    plan = json.loads(path.read_text(encoding="utf-8"))
    # the same file is rewritten by synthesize with the Kokoro identity record
    if plan.get("format") not in (
        "narrator-conformance-plan-v1",
        "narrator-identity-ledger-v1",
    ):
        raise ConformanceError(f"{path} is not a narrator-conformance plan")
    return plan


# ##################################################################
# synthesize
# every narrator segment on the Kokoro stock voice, into a separate tree; the
# project's audio directory is never written here
# the batch synthesis boundary: fills every job's output_path WAV. The
# production route is tts_kokoro_many; a caller may supply any implementation
# with the same contract (an offline one that writes real PCM through
# write_line_wav, for example), so this module depends on an interface rather
# than on a specific engine import.
SynthesizeMany = Callable[[list[dict]], list[Path]]


def kokoro_many(jobs: list[dict]) -> list[Path]:
    from src.arbiter_tts import tts_kokoro_many

    return tts_kokoro_many(jobs)


def synthesize(
    project: Path, voice: str, work: Path, synthesize_many: SynthesizeMany | None = None
) -> dict:
    from src.audio_synth import line_job_cached
    from src.kokoro_voices import ALL_VOICES

    if voice not in ALL_VOICES:
        raise ConformanceError(f"{voice!r} is not a Kokoro voice in the installed bank")
    synthesize_many = synthesize_many or kokoro_many
    project = Path(project)
    plan = load_plan(work)
    staging = Path(work) / STAGING_NAME
    staging.mkdir(exist_ok=True)
    jobs: list[dict] = []
    for s in plan["segments"]:
        out = staging / s["chapter"] / s["line"]
        job = {
            "speaker": NARRATOR,
            "text": s["synthesis_text"],
            "voice": voice,
            "speed": 1.0,
            "output_path": out,
            "display_text": s["display_text"],
            "lexicon_digest": s["lexicon_digest"],
        }
        if not line_job_cached(job):
            jobs.append(job)
    print(
        f"  {len(jobs)} narrator segments to render on Kokoro {voice} (staging {staging})"
    )
    if jobs:
        synthesize_many(jobs)
    # every staged line must now be a bound, cached Kokoro line
    missing = []
    for s in plan["segments"]:
        out = staging / s["chapter"] / s["line"]
        job = {
            "speaker": NARRATOR,
            "text": s["synthesis_text"],
            "display_text": s["display_text"],
            "lexicon_digest": s["lexicon_digest"],
            "output_path": out,
        }
        if not line_job_cached(job):
            missing.append(str(out))
    if missing:
        raise ConformanceError(
            f"{len(missing)} staged narrator lines are not bound after synthesis, e.g. {missing[0]}"
        )
    ledger = {
        "format": "narrator-identity-ledger-v1",
        "project": str(project),
        "lexicon_digest": plan["lexicon_digest"],
        "stock_voice": voice,
        "plan_built": plan["built"],
        "synthesized": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "segments": [
            {**s, "kore_sha256": _sha256(staging / s["chapter"] / s["line"])}
            for s in plan["segments"]
        ],
    }
    (Path(work) / LEDGER_NAME).write_text(
        json.dumps(ledger, indent=1), encoding="utf-8"
    )
    print(
        f"  identity ledger written: {len(ledger['segments'])} narrator segments, every one Kokoro {voice}"
    )
    return ledger


# ##################################################################
# verify
# 100% narrator identity: every narrator segment in the PROJECT carries a
# Kokoro-rendered sha256 from the ledger, and no pre-swap sha survives
def verify(project: Path, work: Path) -> dict:
    project = Path(project)
    ledger = load_plan(work)
    if ledger.get("format") != "narrator-identity-ledger-v1":
        raise ConformanceError(
            "ledger has no Kokoro identity record; run synthesize first"
        )
    voice = ledger["stock_voice"]
    total = len(ledger["segments"])
    kore = mixed = absent = 0
    problems: list[str] = []
    breeze_shas = {
        s["on_disk"]["sha256"] for s in ledger["segments"] if s.get("on_disk")
    }
    for s in ledger["segments"]:
        line_path = project / "audio" / f".lines_{s['chapter']}" / s["line"]
        if not line_path.is_file():
            absent += 1
            problems.append(f"absent: {line_path}")
            continue
        digest = _sha256(line_path)
        if digest == s["kore_sha256"]:
            kore += 1
        elif digest in breeze_shas:
            mixed += 1
            problems.append(f"breeze-narrator line still in project: {line_path}")
        else:
            mixed += 1
            problems.append(
                f"unknown narrator bytes (neither Kore nor a recorded pre-swap line): {line_path}"
            )
    ok = kore == total
    report = {
        "format": "narrator-identity-verification-v1",
        "project": str(project),
        "stock_voice": voice,
        "narrator_segments": total,
        "kore": kore,
        "mixed_or_breeze": mixed,
        "absent": absent,
        "ok": ok,
        "problems": problems[:50],
        "checked": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (Path(work) / "narrator_identity_verification.json").write_text(
        json.dumps(report, indent=1), encoding="utf-8"
    )
    if not ok:
        raise ConformanceError(
            f"narrator identity NOT 100%: {kore}/{total} Kore, {mixed} mixed/breeze, {absent} absent — refusing"
        )
    return report


# ##################################################################
# resume seam
# the ordinary production resume, after the swap. Kept as a module-level
# name so a test can replace it without importing src.pipeline (whose import
# has session-wide side effects for other test modules).
def resume_pipeline(
    source: Path,
    project: Path,
    *,
    display_author: str | None,
    series_required_characters: list[str],
):
    from src.pipeline import run_audiobook_pipeline

    return run_audiobook_pipeline(
        source,
        project,
        display_author=display_author,
        series_required_characters=series_required_characters,
    )


# ##################################################################
# apply
# the only project-writing step, and only at the assembly boundary
def require_boundary(project: Path) -> None:
    from src.audiobook_request import pipeline_pid

    pid = pipeline_pid(project)
    if pid is not None:
        raise ConformanceError(
            f"renderer pid {pid} still holds {project.name}; apply only after it exits and the lock releases"
        )
    lock = project / ".pipeline.lock"
    if lock.exists():
        with lock.open("a+b") as guard:
            try:
                fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise ConformanceError(
                    f"pipeline lock for {project.name} is held; not at the assembly boundary"
                ) from error
            finally:
                fcntl.flock(guard, fcntl.LOCK_UN)


def apply(
    project: Path,
    *,
    source: Path,
    work: Path,
    display_author: str | None,
    resume: bool = True,
) -> dict:
    from src.narrator_stock import pin as pin_stock_voice

    project = Path(project)
    require_boundary(project)
    ledger = load_plan(work)
    if ledger.get("format") != "narrator-identity-ledger-v1":
        raise ConformanceError(
            "ledger has no Kokoro identity record; run synthesize first"
        )
    voice = ledger["stock_voice"]
    staging = Path(work) / STAGING_NAME
    # 1. the project must be at a whole-book boundary: every segment is on disk
    not_rendered = [
        s
        for s in ledger["segments"]
        if not (project / "audio" / f".lines_{s['chapter']}" / s["line"]).is_file()
    ]
    if not_rendered:
        raise ConformanceError(
            f"{len(not_rendered)} narrator segments are not rendered yet (e.g. {not_rendered[0]['chapter']}"
            f"/{not_rendered[0]['line']}); the render is not at its assembly boundary"
        )
    # 2. every pre-swap narrator line must still be exactly what the plan
    #    recorded, so nothing was re-rendered under us between plan and apply
    drifted = []
    for s in ledger["segments"]:
        line_path = project / "audio" / f".lines_{s['chapter']}" / s["line"]
        recorded = (s.get("on_disk") or {}).get("sha256")
        if recorded is None or _sha256(line_path) != recorded:
            drifted.append(str(line_path))
    if drifted:
        raise ConformanceError(
            f"{len(drifted)} narrator lines changed since the plan was built (e.g. {drifted[0]}); rebuild the plan"
        )
    # 3. swap: Kore WAV + its bound sidecar replace the Breeze narrator's,
    #    character lines and ordering untouched
    swapped = 0
    for s in ledger["segments"]:
        src_wav = staging / s["chapter"] / s["line"]
        src_side = src_wav.with_suffix(".json")
        if _sha256(src_wav) != s["kore_sha256"]:
            raise ConformanceError(
                f"staged Kore line {src_wav} no longer matches the ledger; refusing"
            )
        dst_wav = project / "audio" / f".lines_{s['chapter']}" / s["line"]
        dst_side = dst_wav.with_suffix(".json")
        tmp_w = dst_wav.with_suffix(".wav.kore-tmp")
        tmp_s = dst_side.with_suffix(".json.kore-tmp")
        shutil.copyfile(src_wav, tmp_w)
        shutil.copyfile(src_side, tmp_s)
        os.replace(tmp_w, dst_wav)
        os.replace(tmp_s, dst_side)
        swapped += 1
    # 4. the synthesis choke point requires the manifest narrator entry to
    #    carry the pin, else it refuses a pinned project
    manifest_path = project / "breeze_voices.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    voices = json.loads((project / "voices.json").read_text(encoding="utf-8"))
    manifest[NARRATOR] = {
        "kokoro_voice": voice,
        "speed": 1.0,
        "description": voices[NARRATOR]["description"],
    }
    tmp = manifest_path.with_suffix(".json.kore-tmp")
    tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(tmp, manifest_path)
    # 5. pin the stock narrator (idempotent; never repins a different voice)
    pin_stock_voice(project, voice)
    # 6. force every chapter to republish from its now-Kore lines: the
    #    ordinary resume rebuilds any chapter whose .timeline.pending exists
    for chapter_wav in sorted((project / "audio").glob("*.wav")):
        if not chapter_wav.name.endswith(".wav"):
            continue
        chapter_wav.with_suffix(".timeline.pending").touch()
    # 7. the published M4B carries the Breeze narrator; it must be rebuilt
    removed = []
    for m4b in sorted(project.glob("*.m4b")):
        m4b.unlink()
        removed.append(m4b.name)
    for stale in project.glob("*.m4b.part*"):
        stale.unlink()
    for stale in (project / "audio").glob("*.timeline.pending.kore-*"):
        stale.unlink()
    # 8. the narrator was explicitly recast: prove 100% Kore identity line by
    #    line, then record the narrator's new synthesis inputs so the ordinary
    #    resume's audio-binding guard reuses the recast lines (every other
    #    voice binding untouched, so any other changed voice still refuses)
    rebound = rebind_narrator(project, work)
    receipt = {
        "format": "narrator-conformance-apply-v1",
        "project": str(project),
        "stock_voice": voice,
        "swapped_narrator_lines": swapped,
        "lexicon_digest": ledger["lexicon_digest"],
        "removed_m4b": removed,
        "chapters_marked_pending": len(
            list((project / "audio").glob("*.timeline.pending"))
        ),
        "rebound_voice_fingerprints": rebound,
        "applied": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (project / "narrator_conformance_apply_receipt.json").write_text(
        json.dumps(receipt, indent=1), encoding="utf-8"
    )
    print(
        f"  swapped {swapped} narrator lines to Kokoro {voice}; removed {removed}; every chapter marked for republish"
    )
    if resume:
        resume_pipeline(
            source,
            project,
            display_author=display_author,
            series_required_characters=[],
        )
        report = verify(project, work)
        print(
            f"  post-resume narrator identity: {report['kore']}/{report['narrator_segments']} Kore — 100%"
        )
    return receipt


# ##################################################################
# rebind narrator
# only after verify proves every narrator line in the project is the ledger's
# Kore render: record the pinned Kore narrator's inputs in the audio binding.
# Also the recovery for a project applied before apply did this itself.
def rebind_narrator(project: Path, work: Path) -> dict:
    from src.narrator_stock import pinned
    from src.tts_engine import engine_name
    from src.voice_assets import rebind_voice_fingerprints

    project = Path(project)
    report = verify(project, work)
    if pinned(project) != report["stock_voice"]:
        raise ConformanceError(
            f"narrator pin {pinned(project)!r} is not the verified Kore voice {report['stock_voice']!r}"
        )
    changes = rebind_voice_fingerprints(
        project, project / "audio", engine_name(project), {NARRATOR}
    )
    return {
        character: {"before": before, "after": after}
        for character, (before, after) in changes.items()
    }


# ##################################################################
# entry point
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="narrator-conformance")
    parser.add_argument(
        "command",
        choices=("plan", "synthesize", "verify", "apply", "rebind-fingerprint"),
    )
    parser.add_argument("--project", required=True)
    parser.add_argument(
        "--work",
        required=True,
        help="isolated working tree on a healthy volume; never inside the project",
    )
    parser.add_argument("--voice", default="af_kore")
    parser.add_argument(
        "--source", help="the production's EPUB, for the post-apply resume"
    )
    parser.add_argument("--display-author", default=None)
    args = parser.parse_args(argv)
    project = Path(args.project)
    work = work_dir(project, args.work)
    try:
        if args.command == "plan":
            plan = build_plan(project, work)
            print(
                f"  plan: {plan['narrator_segments']} narrator segments "
                f"({plan['rendered_narrator_segments']} rendered) digest {plan['lexicon_digest'][:12]}"
            )
        elif args.command == "synthesize":
            synthesize(project, args.voice, work)
        elif args.command == "verify":
            report = verify(project, work)
            print(
                f"  narrator identity 100%: {report['kore']}/{report['narrator_segments']} Kokoro {report['stock_voice']}"
            )
        elif args.command == "rebind-fingerprint":
            require_boundary(project)
            rebound = rebind_narrator(project, work)
            print(
                f"  narrator audio binding rebound to the verified Kore inputs: {json.dumps(rebound)}"
            )
        else:
            if not args.source:
                parser.error(
                    "apply needs --source (the production's EPUB) for the post-apply resume"
                )
            apply(
                project,
                source=Path(args.source),
                work=args.work,
                display_author=args.display_author,
            )
    except ConformanceError as error:
        print(f"REFUSED: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
