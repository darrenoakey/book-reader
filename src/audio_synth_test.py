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
