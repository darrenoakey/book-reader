"""Narrator conformance: the refusals are the contract.

Offline throughout: no engine, no network, no GPU. ``tts_kokoro_many`` is
replaced by a double that writes deterministic, DISTINCT bytes per line through
the real ``write_line_wav`` (so the sidecar binding is the genuine code path).
Each test pins one invariant that, if it ever regressed, would let a book ship
with two narrators.
"""

import io
import json
import wave
from pathlib import Path

import pytest

from src import narrator_conformance as nc

KORE = "af_kore"
DIGEST = "d" * 64


def _wav_bytes(seed: str, seconds: float = 0.05, rate: int = 24000) -> bytes:
    # distinct, valid PCM per seed: format-identical to what any engine returns
    n = int(seconds * rate)
    samples = bytes(((i * 7 + (hash(seed) & 0xFF)) & 0xFF) for i in range(n * 2))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(samples)
    return buf.getvalue()


def _write_line(
    path: Path, data: bytes, display: str, synth: str, speaker: str
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(io.BytesIO(data)) as w:
        params = type(
            "_P",
            (),
            {
                "sampwidth": w.getsampwidth(),
                "nchannels": w.getnchannels(),
                "framerate": w.getframerate(),
            },
        )()
        frames = w.readframes(w.getnframes())
    from src.audio_synth import write_line_wav

    write_line_wav(
        path,
        frames,
        params,
        {
            "display_text": display,
            "text": synth,
            "speaker": speaker,
            "lexicon_digest": DIGEST,
        },
    )


# ##################################################################
# a two-chapter project: 3 narrator + 2 character segments, all "rendered" by
# a Breeze narrator. Built directly as the renderer would have left it, so the
# tests exercise the real plan/verify/apply code against the real on-disk shape.
def _project(tmp_path: Path) -> tuple[Path, Path, list[dict]]:
    project = tmp_path / "project"
    work = tmp_path / "work"
    (project / "script").mkdir(parents=True)
    (project / "audio").mkdir()
    (project / "voices").mkdir()
    (project / "breeze_voices.json").write_text(
        json.dumps(
            {
                "narrator": {
                    "ref_wav": "voices/narrator.wav",
                    "ref_text": "x",
                    "description": "A steady narrator.",
                },
                "hero": {
                    "ref_wav": "voices/hero.wav",
                    "ref_text": "y",
                    "description": "A hero.",
                },
            }
        ),
        encoding="utf-8",
    )
    (project / "voices.json").write_text(
        json.dumps(
            {
                "narrator": {"description": "A steady narrator."},
                "hero": {"description": "A hero."},
            }
        ),
        encoding="utf-8",
    )
    scripts = {
        "01-one": [
            {"narrator": "First line."},
            {"hero": "Says the hero."},
            {"narrator": "Second line."},
        ],
        "02-two": [{"narrator": "Third line."}, {"hero": "Again."}],
    }
    for stem, rows in scripts.items():
        (project / "script" / f"{stem}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
        )
    # the renderer's on-disk narrator/character lines ("Breeze" bytes)
    segs = [
        ("01-one", "00000", "narrator", "First line."),
        ("01-one", "00001", "hero", "Says the hero."),
        ("01-one", "00002", "narrator", "Second line."),
        ("02-two", "00000", "narrator", "Third line."),
        ("02-two", "00001", "hero", "Again."),
    ]
    for ch, line, spk, text in segs:
        _write_line(
            project / "audio" / f".lines_{ch}" / f"{line}.wav",
            _wav_bytes(f"breeze-{ch}-{line}"),
            text,
            text,
            spk,
        )
    # a published chapter + M4B, as a finished render leaves them
    (project / "audio" / "01-one.wav").write_bytes(b"RIFF" + b"\0" * 200)
    (project / "audio" / "01-one.timeline.json").write_text(
        json.dumps({"lexicon_digest": DIGEST}), encoding="utf-8"
    )
    (project / "Book.m4b").write_bytes(b"M4B" + b"\0" * 100)
    return project, work, segs


def _fake_kokoro(monkeypatch: pytest.MonkeyPatch, calls: list) -> None:
    from src import arbiter_tts

    def many(jobs: list[dict]) -> list[Path]:
        calls.extend(jobs)
        for j in jobs:
            # deterministic Kore bytes, distinct from any Breeze bytes and per line
            data = _wav_bytes(
                f"kore-{j['output_path'].parent.name}-{j['output_path'].name}"
            )
            with wave.open(io.BytesIO(data)) as w:
                params = type(
                    "_P",
                    (),
                    {
                        "sampwidth": w.getsampwidth(),
                        "nchannels": w.getnchannels(),
                        "framerate": w.getframerate(),
                    },
                )()
                frames = w.readframes(w.getnframes())
            from src.audio_synth import write_line_wav

            write_line_wav(j["output_path"], frames, params, j)
        return [j["output_path"] for j in jobs]

    monkeypatch.setattr(arbiter_tts, "tts_kokoro_many", many)
    from src.pronunciation import Pronunciation

    # the genuine Pronunciation type with no lexicon: render() is identity and
    # replacements() yields nothing, exactly like an unlexiconed production
    monkeypatch.setattr(
        "src.pronunciation.resolve_pronunciation",
        lambda p: Pronunciation(DIGEST, {}, None),
    )


# ##################################################################
# plan
def test_plan_enumerates_every_narrator_segment_and_records_preswap_sha(
    tmp_path: Path, monkeypatch
) -> None:
    project, work, segs = _project(tmp_path)
    _fake_kokoro(monkeypatch, [])
    plan = nc.build_plan(project, work)
    narrator = [s for s in segs if s[2] == "narrator"]
    assert plan["narrator_segments"] == len(narrator) == 3
    assert plan["rendered_narrator_segments"] == 3
    assert plan["lexicon_digest"] == DIGEST
    for s in plan["segments"]:
        assert s["on_disk"]["sha256"] == nc._sha256(
            project / "audio" / f".lines_{s['chapter']}" / s["line"]
        )
        assert s["on_disk"]["bound_speaker"] == "narrator"
    assert not (
        project / nc.LEDGER_NAME
    ).exists()  # the plan never writes into the live project
    assert (work / nc.LEDGER_NAME).exists()


def test_plan_refuses_when_disk_disagrees_with_the_plan(
    tmp_path: Path, monkeypatch
) -> None:
    project, work, _ = _project(tmp_path)
    _fake_kokoro(monkeypatch, [])
    side = project / "audio" / ".lines_01-one" / "00000.json"
    bound = json.loads(side.read_text())
    bound["synthesis_text"] = "Something else was rendered here."
    side.write_text(json.dumps(bound))
    with pytest.raises(nc.ConformanceError, match="disagrees with the plan"):
        nc.build_plan(project, work)


def test_plan_requires_an_isolated_work_tree(tmp_path: Path) -> None:
    with pytest.raises(nc.ConformanceError, match="--work is required"):
        nc.work_dir(tmp_path, None)


# ##################################################################
# synthesize: separate tree, every narrator line on the stock voice
def test_synthesize_stages_kore_outside_the_project_and_writes_the_ledger(
    tmp_path: Path, monkeypatch
) -> None:
    project, work, _ = _project(tmp_path)
    calls: list = []
    _fake_kokoro(monkeypatch, calls)
    nc.build_plan(project, work)
    ledger = nc.synthesize(project, KORE, work)
    assert len(calls) == 3 and all(
        j["voice"] == KORE and j["speaker"] == "narrator" for j in calls
    )
    # synthesis text, never display text, is what the engine is asked to speak
    assert all(
        j["text"] == j["display_text"] for j in calls
    )  # no lexicon respelling in this fixture
    staging = work / nc.STAGING_NAME
    assert (
        ledger["format"] == "narrator-identity-ledger-v1"
        and ledger["stock_voice"] == KORE
    )
    for s in ledger["segments"]:
        staged = staging / s["chapter"] / s["line"]
        assert staged.is_file() and staged.with_suffix(".json").is_file()
        assert nc._sha256(staged) == s["kore_sha256"] != s["on_disk"]["sha256"]
    # the live project's narrator lines are untouched by synthesize
    assert (
        nc._sha256(project / "audio" / ".lines_01-one" / "00000.wav")
        != ledger["segments"][0]["kore_sha256"]
    )
    assert not (project / nc.STAGING_NAME).exists()


def test_synthesize_rejects_a_voice_outside_the_bank(
    tmp_path: Path, monkeypatch
) -> None:
    project, work, _ = _project(tmp_path)
    _fake_kokoro(monkeypatch, [])
    nc.build_plan(project, work)
    with pytest.raises(nc.ConformanceError, match="not a Kokoro voice"):
        nc.synthesize(project, "af_nobody", work)


# ##################################################################
# verify: 100% identity or refuse
def test_verify_refuses_mixed_narrator(tmp_path: Path, monkeypatch) -> None:
    project, work, _ = _project(tmp_path)
    _fake_kokoro(monkeypatch, [])
    nc.build_plan(project, work)
    ledger = nc.synthesize(project, KORE, work)
    # swap ONE narrator line to Kore, leave two as Breeze: a mixed book
    s0 = ledger["segments"][0]
    shutil_copy(
        work / nc.STAGING_NAME / s0["chapter"] / s0["line"],
        project / "audio" / f".lines_{s0['chapter']}" / s0["line"],
    )
    with pytest.raises(nc.ConformanceError, match="narrator identity NOT 100%"):
        nc.verify(project, work)
    report = json.loads((work / "narrator_identity_verification.json").read_text())
    assert report["kore"] == 1 and report["mixed_or_breeze"] == 2 and not report["ok"]


def test_verify_refuses_unknown_narrator_bytes(tmp_path: Path, monkeypatch) -> None:
    project, work, _ = _project(tmp_path)
    _fake_kokoro(monkeypatch, [])
    nc.build_plan(project, work)
    nc.synthesize(project, KORE, work)
    s0 = json.loads((work / nc.LEDGER_NAME).read_text())["segments"][0]
    (project / "audio" / f".lines_{s0['chapter']}" / s0["line"]).write_bytes(
        _wav_bytes("neither")
    )
    with pytest.raises(nc.ConformanceError, match="NOT 100%"):
        nc.verify(project, work)
    report = json.loads((work / "narrator_identity_verification.json").read_text())
    assert any("unknown narrator bytes" in p for p in report["problems"])


def test_verify_passes_only_when_every_narrator_line_is_kore(
    tmp_path: Path, monkeypatch
) -> None:
    project, work, _ = _project(tmp_path)
    _fake_kokoro(monkeypatch, [])
    nc.build_plan(project, work)
    ledger = nc.synthesize(project, KORE, work)
    for s in ledger["segments"]:
        shutil_copy(
            work / nc.STAGING_NAME / s["chapter"] / s["line"],
            project / "audio" / f".lines_{s['chapter']}" / s["line"],
        )
        shutil_copy(
            work / nc.STAGING_NAME / s["chapter"] / s["line"].replace(".wav", ".json"),
            project
            / "audio"
            / f".lines_{s['chapter']}"
            / s["line"].replace(".wav", ".json"),
        )
    report = nc.verify(project, work)
    assert report["ok"] and report["kore"] == report["narrator_segments"] == 3


def test_verify_refuses_before_synthesize(tmp_path: Path, monkeypatch) -> None:
    project, work, _ = _project(tmp_path)
    _fake_kokoro(monkeypatch, [])
    nc.build_plan(project, work)
    with pytest.raises(nc.ConformanceError, match="run synthesize first"):
        nc.verify(project, work)


# ##################################################################
# apply: the only project-writing step, and only at the boundary
def test_apply_refuses_while_the_renderer_holds_the_lock(
    tmp_path: Path, monkeypatch
) -> None:
    project, work, _ = _project(tmp_path)
    _fake_kokoro(monkeypatch, [])
    nc.build_plan(project, work)
    nc.synthesize(project, KORE, work)
    (project / ".pipeline.lock").write_text("98598\n")
    from src import audiobook_request

    monkeypatch.setattr(audiobook_request, "live_pid", lambda pid: True)
    with pytest.raises(nc.ConformanceError, match="renderer pid 98598 still holds"):
        nc.require_boundary(project)


def test_apply_refuses_when_the_lock_file_is_held(tmp_path: Path, monkeypatch) -> None:
    import fcntl

    project, _, _ = _project(tmp_path)
    from src import audiobook_request

    monkeypatch.setattr(audiobook_request, "pipeline_pid", lambda p: None)
    lock = project / ".pipeline.lock"
    lock.write_text("")
    with lock.open("a+b") as holder:
        fcntl.flock(holder, fcntl.LOCK_EX)
        with pytest.raises(nc.ConformanceError, match="not at the assembly boundary"):
            nc.require_boundary(project)


def test_apply_refuses_when_narrator_lines_drifted_since_the_plan(
    tmp_path: Path, monkeypatch
) -> None:
    project, work, _ = _project(tmp_path)
    _fake_kokoro(monkeypatch, [])
    nc.build_plan(project, work)
    nc.synthesize(project, KORE, work)
    from src import audiobook_request

    monkeypatch.setattr(audiobook_request, "pipeline_pid", lambda p: None)
    (project / "audio" / ".lines_01-one" / "00000.wav").write_bytes(
        _wav_bytes("re-rendered")
    )
    with pytest.raises(nc.ConformanceError, match="changed since the plan was built"):
        nc.apply(
            project,
            source=tmp_path / "book.epub",
            work=work,
            display_author=None,
            resume=False,
        )


def test_apply_refuses_when_the_render_is_not_at_a_whole_book_boundary(
    tmp_path: Path, monkeypatch
) -> None:
    project, work, _ = _project(tmp_path)
    _fake_kokoro(monkeypatch, [])
    nc.build_plan(project, work)
    nc.synthesize(project, KORE, work)
    from src import audiobook_request

    monkeypatch.setattr(audiobook_request, "pipeline_pid", lambda p: None)
    (project / "audio" / ".lines_02-two" / "00000.wav").unlink()
    with pytest.raises(nc.ConformanceError, match="not rendered yet"):
        nc.apply(
            project,
            source=tmp_path / "book.epub",
            work=work,
            display_author=None,
            resume=False,
        )


def test_apply_swaps_narrator_only_and_forces_republish(
    tmp_path: Path, monkeypatch
) -> None:
    project, work, _ = _project(tmp_path)
    _fake_kokoro(monkeypatch, [])
    nc.build_plan(project, work)
    nc.synthesize(project, KORE, work)
    from src import audiobook_request

    monkeypatch.setattr(audiobook_request, "pipeline_pid", lambda p: None)
    hero_before = _line_wavs(project, "hero")
    receipt = nc.apply(
        project,
        source=tmp_path / "book.epub",
        work=work,
        display_author=None,
        resume=False,
    )
    # every narrator line is now the Kore bytes and verifies 100%
    report = nc.verify(project, work)
    assert report["ok"] and report["kore"] == 3
    assert receipt["swapped_narrator_lines"] == 3
    # character lines: byte-identical, untouched
    hero_after = _line_wavs(project, "hero")
    assert hero_before == hero_after and len(hero_after) == 2
    # the synthesis choke point's prerequisites: manifest pin entry + stock pin file
    assert json.loads((project / "breeze_voices.json").read_text())["narrator"] == {
        "kokoro_voice": KORE,
        "speed": 1.0,
        "description": "A steady narrator.",
    }
    assert (project / "narrator_stock_voice.txt").read_text().strip() == KORE
    # every chapter forced to republish; the stale M4B removed
    assert (project / "audio" / "01-one.timeline.pending").exists()
    assert not (project / "Book.m4b").exists() and receipt["removed_m4b"] == [
        "Book.m4b"
    ]
    assert receipt["chapters_marked_pending"] == 1


def test_apply_resume_runs_the_real_pipeline_then_verifies(
    tmp_path: Path, monkeypatch
) -> None:
    project, work, _ = _project(tmp_path)
    _fake_kokoro(monkeypatch, [])
    nc.build_plan(project, work)
    nc.synthesize(project, KORE, work)
    from src import audiobook_request

    monkeypatch.setattr(audiobook_request, "pipeline_pid", lambda p: None)
    ran: list = []

    def fake_pipeline(
        source, project, display_author=None, series_required_characters=None
    ):
        ran.append((source, project, display_author))

    # patch the module's own seam: importing src.pipeline (-> character_analysis)
    # from a test has session-wide side effects for other test modules
    monkeypatch.setattr(nc, "resume_pipeline", fake_pipeline)
    nc.apply(
        project, source=Path("book.epub"), work=work, display_author="Anne McCaffrey"
    )
    assert ran == [(Path("book.epub"), project, "Anne McCaffrey")]


def test_resume_seam_delegates_to_the_real_pipeline(monkeypatch) -> None:
    # the seam must call the genuine run_audiobook_pipeline with the exact
    # arguments; the only test that imports src.pipeline, deliberately
    import src.pipeline

    seen: list = []
    monkeypatch.setattr(
        src.pipeline,
        "run_audiobook_pipeline",
        lambda *a, **k: seen.append((a, k)) or "M4B",
    )
    assert (
        nc.resume_pipeline(
            Path("s.epub"),
            Path("p"),
            display_author="Anne McCaffrey",
            series_required_characters=[],
        )
        == "M4B"
    )
    assert seen == [
        (
            (Path("s.epub"), Path("p")),
            {"display_author": "Anne McCaffrey", "series_required_characters": []},
        )
    ]


def test_apply_staged_line_must_match_the_ledger(tmp_path: Path, monkeypatch) -> None:
    project, work, _ = _project(tmp_path)
    _fake_kokoro(monkeypatch, [])
    nc.build_plan(project, work)
    ledger = nc.synthesize(project, KORE, work)
    from src import audiobook_request

    monkeypatch.setattr(audiobook_request, "pipeline_pid", lambda p: None)
    s0 = ledger["segments"][0]
    (work / nc.STAGING_NAME / s0["chapter"] / s0["line"]).write_bytes(
        _wav_bytes("tampered")
    )
    with pytest.raises(nc.ConformanceError, match="no longer matches the ledger"):
        nc.apply(
            project,
            source=tmp_path / "b.epub",
            work=work,
            display_author=None,
            resume=False,
        )
    # nothing was swapped: the first mismatch stops apply before any replace
    assert (
        nc._sha256(project / "audio" / f".lines_{s0['chapter']}" / s0["line"])
        == s0["on_disk"]["sha256"]
    )


# ##################################################################
def _speaker(path: Path) -> str:
    # only line WAVs (under a .lines_* dir) carry a provenance sidecar; a
    # published chapter WAV has a .timeline.json and no speaker
    return json.loads(path.with_suffix(".json").read_text()).get("speaker")


def _line_wavs(project: Path, speaker: str) -> dict:
    return {
        p: nc._sha256(p)
        for p in (project / "audio").glob(".lines_*/*.wav")
        if _speaker(p) == speaker
    }


def shutil_copy(src: Path, dst: Path) -> None:
    import shutil

    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
