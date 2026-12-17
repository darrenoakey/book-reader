"""Real integration tests for chapter audio assembly.

The GPU voice-cloning / TTS path (tts_engine.synthesize_jobs) is exercised by
its own module; here we cover audio_synth's own logic against the CURRENT API:
line splitting, real ffmpeg concatenation of real wavs, idempotent skipping,
and the speaker-fallback validation. No mocks — ffmpeg is invoked for real.
"""

import subprocess
import tempfile
from pathlib import Path

import pytest

from src.audio_synth import concat_wavs, split_long_text, synthesize_chapter
from src.data_recovery import DataIssue, RecoveryLedger


# ##################################################################
# wav duration
# return duration of a wav file in seconds via ffprobe
def wav_duration(path: Path) -> float:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    return float(out.strip())


# ##################################################################
# make tone wav
# generate a real short sine-tone wav via ffmpeg for concat tests
def make_tone_wav(path: Path, seconds: float = 0.5) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=440:duration={seconds}",
        "-ar",
        "24000",
        "-ac",
        "1",
        str(path),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr


# ##################################################################
# test split long text
# long lines split into sentence chunks each within the word budget
def test_split_long_text() -> None:
    assert split_long_text("Short line.") == ["Short line."]
    long = " ".join(f"Sentence number {i} here." for i in range(20))
    chunks = split_long_text(long, max_words=35)
    assert len(chunks) > 1
    for c in chunks:
        # each chunk is within budget, unless it is a single overlong sentence
        assert len(c.split()) <= 35 or c.count(".") == 1


# ##################################################################
# test concat wavs real
# real ffmpeg concatenation of two real tone wavs into one longer wav
def test_concat_wavs_real() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        a, b = tmp / "a.wav", tmp / "b.wav"
        make_tone_wav(a, 0.5)
        make_tone_wav(b, 0.5)
        out = tmp / "new-hour" / "audio" / "out.wav"
        assert not out.parent.exists()
        concat_wavs([a, b], out)
        assert out.exists()
        assert wav_duration(out) > 0.9  # ~1.0s combined


# ##################################################################
# test concat wavs empty
# concatenating nothing is a hard error, not a silent empty file
def test_concat_wavs_empty() -> None:
    with tempfile.TemporaryDirectory() as tmpdir, pytest.raises(ValueError):
        concat_wavs([], Path(tmpdir) / "out.wav")


# ##################################################################
# test synthesize chapter idempotent
# an already-synthesized chapter wav is never overwritten
def test_synthesize_chapter_idempotent() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        audio_dir = tmp / "audio"
        voices_dir = tmp / "voices"
        audio_dir.mkdir()
        script_path = tmp / "01-test.jsonl"
        script_path.write_text('{"narrator": "Hello"}\n')
        existing = audio_dir / "01-test.wav"
        existing.write_text("PRESERVED")
        result_path = synthesize_chapter(script_path, audio_dir, voices_dir, {"narrator"})
        assert existing.read_text() == "PRESERVED"
        assert result_path == existing


# ##################################################################
# test synthesize chapter unknown speaker
# a line for an unknown speaker with no narrator fallback is quarantined with evidence; a chapter with no usable line is a typed data issue
def test_synthesize_chapter_unknown_speaker() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        audio_dir = tmp / "audio"
        voices_dir = tmp / "voices"
        audio_dir.mkdir()
        script_path = tmp / "02-test.jsonl"
        script_path.write_text('{"ghost": "boo"}\n')
        with pytest.raises(DataIssue) as caught:
            synthesize_chapter(script_path, audio_dir, voices_dir, {"alice"})
        assert caught.value.code == "script_no_usable_lines"
        recorded = RecoveryLedger(tmp).entries()
        assert [r["code"] for r in recorded] == ["script_speaker_unknown"]
        assert recorded[0]["evidence"]["line"] == 1


# ##################################################################
# test line cache binding across interruption
# a real synthesized line wav + sidecar written at the write boundary (the
# engine path) survives plan_chapter re-planning as a cache hit, while a wav
# with no sidecar is scheduled for replacement as untrusted
def test_plan_chapter_cache_hit_after_write_boundary_binding() -> None:
    import json as _json

    from src.audio_synth import plan_chapter, write_line_wav

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        project = tmp / "production"
        audio_dir = project / "audio"
        audio_dir.mkdir(parents=True)
        # a real lexicon so the line cache binds digests
        (project / "pronunciation.json").write_text(
            _json.dumps({"format": "pronunciation-lexicon-v1", "entries": {"Menolly": "MEH-nol-lee"}}),
            encoding="utf-8",
        )
        script_path = project / "01-test.jsonl"
        script_path.write_text('{"narrator": "Menolly sang."}\n', encoding="utf-8")

        _, line_paths, jobs, _ = plan_chapter(script_path, audio_dir, project / "voices", {"narrator"})
        assert len(jobs) == 1 and jobs[0]["lexicon_digest"]

        class _P:
            sampwidth = 2
            nchannels = 1
            framerate = 24000

        # the engine's write boundary: real wav bytes + sidecar bound together
        write_line_wav(line_paths[0], b"\x00\x00" * 2000, _P, jobs[0])
        _, _, jobs2, _ = plan_chapter(script_path, audio_dir, project / "voices", {"narrator"})
        assert jobs2 == []  # completed line is a valid cache hit, not re-synthesized

        # An unbound WAV must be replanned without deleting its bytes.
        unbound_wav = line_paths[0].read_bytes()
        sidecar = line_paths[0].with_suffix(".json")
        sidecar.unlink()
        _, _, jobs3, _ = plan_chapter(script_path, audio_dir, project / "voices", {"narrator"})
        assert len(jobs3) == 1 and jobs3[0]["output_path"] == line_paths[0]
        assert line_paths[0].read_bytes() == unbound_wav


# ##################################################################
# test interruption durability across processes
# real interruption, no patched engine: a child process runs the REAL plan
# and write-boundary path (plan_chapter + write_line_wav, exactly what every
# engine slicer calls) for a 3-line lexicon chapter, binds the first line,
# then is SIGKILLed. The parent's resume re-plan must keep the bound line as
# a cache hit and re-plan only the two lines the kill prevented.
def test_interrupted_writer_process_leaves_resumable_lines(tmp_path: Path) -> None:
    import json as _json
    import os as _os
    import signal as _signal
    import subprocess as _subprocess
    import sys as _sys

    from src.audio_synth import plan_chapter

    project = tmp_path / "production"
    project.mkdir()
    (project / "pronunciation.json").write_text(
        _json.dumps({"format": "pronunciation-lexicon-v1", "entries": {"Menolly": "MEH-nol-lee"}}),
        encoding="utf-8",
    )
    line = "Menolly sang a ballad for the weyr."
    script_path = project / "01-ch.jsonl"
    script_path.write_text("".join(_json.dumps({"narrator": line}) + "\n" for _ in range(3)), encoding="utf-8")
    audio_dir = project / "audio"
    audio_dir.mkdir()

    # the child does real work then blocks forever before line 2; the parent
    # SIGKILLs it mid-run — a genuine hard interruption, not a simulated one.
    child_src = f"""
import json, time
from pathlib import Path
from src.audio_synth import plan_chapter, write_line_wav

class _P:
    sampwidth = 2
    nchannels = 1
    framerate = 24000

project = Path({str(project)!r})
_, line_paths, jobs, _ = plan_chapter(project / "01-ch.jsonl", project / "audio", project / "voices", {{"narrator"}})
write_line_wav(line_paths[0], b"\\x00\\x00" * 2000, _P, jobs[0])
print("BOUND", flush=True)
time.sleep(3600)
"""
    child = _subprocess.Popen(
        [_sys.executable, "-c", child_src],
        cwd=Path(__file__).parent.parent,
        stdout=_subprocess.PIPE,
        text=True,
        env={**_os.environ, "PYTHONPATH": str(Path(__file__).parent.parent)},
    )
    try:
        assert child.stdout is not None
        assert child.stdout.readline().strip() == "BOUND"  # first line durably written + bound
    finally:
        child.send_signal(_signal.SIGKILL)
        child.wait()
        if child.stdout is not None:
            child.stdout.close()

    # resume in this process: the killed run's bound line survives as a cache
    # hit; only the two lines the kill prevented are re-planned.
    _, line_paths, jobs, _ = plan_chapter(script_path, audio_dir, project / "voices", {"narrator"})
    assert [j["output_path"] for j in jobs] == line_paths[1:]
    bound = _json.loads(line_paths[0].with_suffix(".json").read_text(encoding="utf-8"))
    assert bound["display_text"] == line
    assert bound["synthesis_text"] == "MEH-nol-lee sang a ballad for the weyr."
    assert bound["speaker"] == "narrator"
    assert bound["lexicon_digest"]


# ##################################################################
# test truncated payload never binds
# a frame-misaligned engine payload (a truncated batch slice) is refused at
# the write boundary before any wav bytes or sidecar land.
def test_write_line_wav_refuses_truncated_payload(tmp_path: Path) -> None:
    from src.audio_synth import write_line_wav

    class _P:
        sampwidth = 2
        nchannels = 1
        framerate = 24000

    job = {
        "speaker": "narrator",
        "text": "MEH-nol-lee sang.",
        "display_text": "Menolly sang.",
        "lexicon_digest": "digest-abc",
        "output_path": tmp_path / "line.wav",
    }
    with pytest.raises(ValueError, match="truncated wav payload"):
        write_line_wav(tmp_path / "line.wav", b"\x00\x00" * 100 + b"\x00", _P, job)
    assert not (tmp_path / "line.wav").exists()
    assert not (tmp_path / "line.json").exists()
    assert not (tmp_path / "line.wav.partial").exists()


# ##################################################################
# test lexicon edits re-synthesize only the lines that speak them
# the whole-lexicon digest is provenance, not identity: an unrelated entry, or a
# change in how the digest is computed, must not discard finished speech
def test_lexicon_change_keeps_lines_with_identical_synthesis_text(tmp_path) -> None:
    import json as _json

    from src.audio_synth import plan_chapter, write_line_wav

    class _P:
        sampwidth = 2
        nchannels = 1
        framerate = 24000

    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    script = tmp_path / "01-test.jsonl"
    script.write_text('{"narrator": "Menolly sang."}\n{"narrator": "The weyr slept."}\n', encoding="utf-8")

    def lexicon(entries: dict) -> None:
        (tmp_path / "pronunciation.json").write_text(
            _json.dumps({"format": "pronunciation-lexicon-v1", "entries": entries}), encoding="utf-8"
        )

    def plan():
        return plan_chapter(script, audio_dir, tmp_path / "voices", {"narrator"})

    lexicon({"Menolly": "MEH-nol-lee"})
    _, paths, jobs, _ = plan()
    assert len(jobs) == 2
    for job in jobs:
        write_line_wav(job["output_path"], b"\x01\x00" * 2000, _P, job)
    audio = [path.read_bytes() for path in paths]

    # an unrelated entry, then a digest computed differently by another release
    lexicon({"Menolly": "MEH-nol-lee", "Robinton": "ROB-in-ton"})
    assert plan()[2] == []
    for path in paths:
        sidecar = path.with_suffix(".json")
        sidecar.write_text(_json.dumps({**_json.loads(sidecar.read_text()), "lexicon_digest": "f" * 64}))
    assert plan()[2] == []
    assert [path.read_bytes() for path in paths] == audio

    # a respelling that is spoken invalidates exactly its own line
    lexicon({"Menolly": "meh-NOH-lee"})
    assert [job["output_path"] for job in plan()[2]] == [paths[0]]
    # and a revoked or foreign sidecar is still never trusted
    paths[1].with_suffix(".json").write_text("{}")
    assert [job["output_path"] for job in plan()[2]] == paths


# ##################################################################
# test crash mid-chapter
# a run that dies part way through the second chapter resumes with only the
# unfinished lines, and its chapters are byte-identical to an unbroken run
def test_crash_resume_redoes_nothing_and_matches_an_unbroken_run(tmp_path, monkeypatch) -> None:
    import hashlib
    import json as _json

    from src import audio_synth, tts_engine
    from src.voice_assets_test import prepared_project_at

    class _P:
        sampwidth = 2
        nchannels = 1
        framerate = 24000

    spoken: list[str] = []
    budget = {"left": 10**6}

    def engine(jobs, _output_dir) -> None:
        for job in jobs:
            if not budget["left"]:
                raise ConnectionError("Host is down")
            budget["left"] -= 1
            spoken.append(job["text"])
            tone = hashlib.sha256(job["text"].encode()).digest() * 100
            audio_synth.write_line_wav(job["output_path"], tone, _P, job)

    monkeypatch.setattr(tts_engine, "synthesize_jobs", engine)

    def build(name: str) -> Path:
        project = tmp_path / name
        project.mkdir()
        prepared_project_at(project)
        (project / "script").mkdir(exist_ok=True)
        for chapter in (1, 2):
            lines = [_json.dumps({"a": f"Chapter {chapter} line {n} about Menolly."}) for n in range(5)]
            (project / "script" / f"0{chapter}-c.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
        (project / "pronunciation.json").write_text(
            _json.dumps({"format": "pronunciation-lexicon-v1", "entries": {"Menolly": "MEH-nol-lee"}}), encoding="utf-8"
        )
        return project

    unbroken = audio_synth.synthesize_all_chapters(build("unbroken"))
    assert len(spoken) == 10
    spoken.clear()
    broken = build("broken")
    budget["left"] = 7
    with pytest.raises(ConnectionError):
        audio_synth.synthesize_all_chapters(broken)
    budget["left"] = 10**6
    resumed = audio_synth.synthesize_all_chapters(broken)
    assert len(spoken) == 10 and len(set(spoken)) == 10
    assert [p.read_bytes() for p in resumed] == [p.read_bytes() for p in unbroken]
    audio_synth.synthesize_all_chapters(broken)
    assert len(spoken) == 10


# ##################################################################
# test one-name correction
# chapter 1 speaks one name, chapter 2 another, chapter 3 none. Correcting one
# name, or a parent's edit to a name this book pins, leaves the rest untouched
def test_one_name_correction_rebuilds_only_the_chapter_that_speaks_it(tmp_path, monkeypatch) -> None:
    import json as _json

    from src import audio_synth, tts_engine
    from src.series_voices import set_series_parent
    from src.voice_assets_test import prepared_project_at

    class _P:
        sampwidth = 2
        nchannels = 1
        framerate = 24000

    spoken: list[str] = []

    def engine(jobs, _output_dir) -> None:
        for job in jobs:
            spoken.append(job["text"])
            audio_synth.write_line_wav(job["output_path"], job["text"].encode().ljust(4000, b"\0"), _P, job)

    monkeypatch.setattr(tts_engine, "synthesize_jobs", engine)

    def lexicon(project: Path, entries: dict) -> None:
        (project / "pronunciation.json").write_text(
            _json.dumps({"format": "pronunciation-lexicon-v1", "entries": entries}), encoding="utf-8"
        )

    parent, book = tmp_path / "parent", tmp_path / "book"
    for project in (parent, book):
        project.mkdir()
        prepared_project_at(project)
    (parent / "breeze_voices.json").exists() or (parent / "breeze_voices.json").write_text("{}")
    set_series_parent(book, parent)
    lexicon(parent, {"Qevrin": "KEV-rin", "Talsa": "TAL-sah"})
    lexicon(book, {"Qevrin": "KEV-rin"})  # pinned by this book; Talsa stays inherited
    (book / "script").mkdir(exist_ok=True)
    for chapter, name in enumerate(("Qevrin", "Talsa", "Nobody"), 1):
        lines = [_json.dumps({"a": f"{name} spoke."}), _json.dumps({"a": f"Plain line {chapter}."})]
        (book / "script" / f"0{chapter}-c.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def run() -> list[tuple[int, bytes]]:
        spoken.clear()
        return [(wav.stat().st_ino, wav.read_bytes()) for wav in sorted(audio_synth.synthesize_all_chapters(book))]

    first = run()
    assert len(spoken) == 6
    lexicon(parent, {"Qevrin": "parent-edit", "Talsa": "TAL-sah", "Unused": "UN-yoozd"})
    assert run() == first and spoken == []
    lexicon(book, {"Qevrin": "KEV-rin", "Talsa": "tal-SAY"})
    corrected = run()
    assert spoken == ["tal-SAY spoke."]
    assert corrected[0] == first[0] and corrected[2] == first[2] and corrected[1][1] != first[1][1]
    assert audio_synth.pronunciation_cache_current(book)
    # a newly covered name reaches a chapter that had no entries before
    lexicon(book, {"Qevrin": "KEV-rin", "Talsa": "tal-SAY", "Nobody": "NOH-bod-ee"})
    assert run()[:2] == corrected[:2] and spoken == ["NOH-bod-ee spoke."]


def test_chapter_with_a_song_is_never_carried_over(tmp_path) -> None:
    from src.audio_synth import spoken_lexicon
    from src.pronunciation import resolve_pronunciation

    script = tmp_path / "01-c.jsonl"
    script.write_text('{"a": "Plain."}\n{"a": {"song": {"lyrics": "La", "title": "T", "song_id": "s"}}}\n')
    assert spoken_lexicon(script, resolve_pronunciation(tmp_path)) is None
