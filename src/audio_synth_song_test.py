"""Tests for the audio_synth song-entry branch.

A song script entry must become ONE line whose wav comes from the music cache;
a cache miss with a failing generator falls back to narrating the lyrics and
records a data issue. The music generator is replaced at music_gen.generate; the
line-wav plumbing (hardlink, timeline metadata) runs for real.
"""

import json
import subprocess
from pathlib import Path

import pytest

from src import audio_synth, music_gen
from src.data_recovery import RecoveryLedger
from src.media_tools import ffmpeg


def _tone(path: Path, seconds: float = 1.0) -> None:
    cmd = [ffmpeg(), "-y", "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}", "-ar", "24000", "-ac", "1", str(path)]
    r = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr


def _project(tmp_path: Path) -> Path:
    project = tmp_path / "proj"
    (project / "script").mkdir(parents=True)
    (project / "audio").mkdir(parents=True)
    return project


SONG_LINE = {
    "menolly": {
        "song": {
            "lyrics": "The little queen all golden\nFlew hissing at the sea.",
            "style": "gentle folk ballad",
            "song_id": "abc123def456",
            "title": "The Little Queen",
        }
    }
}


# ##################################################################
# cache hit -> one song line
# when the song wav is already cached, plan_chapter emits a single line whose
# path is the (hardlinked) cached song, no TTS job for it.
def test_plan_chapter_song_cache_hit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = _project(tmp_path)
    script = project / "script" / "01-chapter.jsonl"
    script.write_text(
        json.dumps({"narrator": "She sang."}) + "\n" + json.dumps(SONG_LINE) + "\n",
        encoding="utf-8",
    )
    # seed the music cache with a real wav.
    cached = music_gen.cache_dir(project) / "abc123def456.wav"
    cached.parent.mkdir(parents=True, exist_ok=True)
    _tone(cached, 2.0)
    (music_gen.cache_dir(project) / "abc123def456.json").write_text("{}", encoding="utf-8")

    ledger = RecoveryLedger(project)
    _wav, _line_paths, jobs, line_meta = audio_synth.plan_chapter(
        script, project / "audio", project / "voices", {"narrator", "menolly"}, ledger
    )
    # narrator line (split maybe 1) + exactly one song line.
    song_meta = [m for m in line_meta if m["speaker"].endswith("(song)")]
    assert len(song_meta) == 1
    assert song_meta[0]["text"] == "[song: The Little Queen]"
    assert song_meta[0]["path"].is_file()
    # the song line did not create a TTS job (only narrator line did, if any).
    assert all(j["speaker"] != "menolly" or "song" not in j["text"] for j in jobs)


# ##################################################################
# cache miss + generation failure -> narrate the lyrics instead
def test_plan_chapter_song_failure_narrates_lyrics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = _project(tmp_path)
    script = project / "script" / "01-chapter.jsonl"
    script.write_text(json.dumps(SONG_LINE) + "\n", encoding="utf-8")

    def boom(*a, **k):
        raise music_gen.MusicGenerationError("arbiter down")

    monkeypatch.setattr(music_gen, "generate", boom)
    monkeypatch.setattr(music_gen, "narration_loudness", lambda *a, **k: None)

    ledger = RecoveryLedger(project)
    _wav, _line_paths, jobs, line_meta = audio_synth.plan_chapter(
        script, project / "audio", project / "voices", {"narrator", "menolly"}, ledger
    )
    # no song line; lyrics narrated instead as normal TTS jobs.
    assert all(not m["speaker"].endswith("(song)") for m in line_meta)
    assert len(jobs) >= 1
    joined = " ".join(j["text"] for j in jobs)
    assert "little queen all golden" in joined
    rows = ledger.entries()
    assert any(r["code"] == "song_generation_failed" for r in rows)


def test_plan_chapter_uses_derived_song_and_replaces_stale_line_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import base64
    import wave

    import numpy as np

    project = _project(tmp_path)
    script = project / "script" / "01-chapter.jsonl"
    script.write_text(json.dumps(SONG_LINE) + "\n", encoding="utf-8")

    # Seed a 32s raw song with 12s intro + 6s vocals + 14s outro (26s instrumental -> capped to 10s).
    sr = 24000
    dur = 32.0
    t = np.arange(int(dur * sr), dtype=np.float32) / sr
    bed = 0.10 * np.sin(2.0 * np.pi * 220.0 * t)
    vocals = np.zeros_like(t)
    vm = (t >= 12.0) & (t < 18.0)
    vocals[vm] = 0.45 * np.sin(2.0 * np.pi * 660.0 * t[vm])
    mix = bed + vocals

    def write_wav(path: Path, samples: np.ndarray) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        pcm = np.round(np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
        with wave.open(str(path), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(sr)
            handle.writeframes(pcm.tobytes())

    raw_song = music_gen.cache_dir(project) / "abc123def456.wav"
    write_wav(raw_song, mix)
    (music_gen.cache_dir(project) / "abc123def456.json").write_text("{}", encoding="utf-8")

    # Pre-seed an unbound legacy line wav (e.g. old untrimmed hardlink before versioning).
    legacy_line = project / "audio" / ".lines_01-chapter" / "00000.wav"
    legacy_line.parent.mkdir(parents=True, exist_ok=True)
    _tone(legacy_line, 32.0)

    vocals_wav = tmp_path / "v.wav"
    write_wav(vocals_wav, vocals)
    vocals_b64 = base64.b64encode(vocals_wav.read_bytes()).decode("ascii")

    class LocalDemucs:
        def submit(self, job_type, who=None, why=None, **params):
            return "demucs-song-1"

        def status(self, job_id):
            return {"status": "completed", "result": {"vocals_b64": vocals_b64, "duration_seconds": dur}}

    monkeypatch.setattr(music_gen, "_client", lambda timeout=60: LocalDemucs())

    ledger = RecoveryLedger(project)
    _wav, line_paths, jobs, line_meta = audio_synth.plan_chapter(
        script, project / "audio", project / "voices", {"narrator", "menolly"}, ledger
    )
    assert jobs == []
    assert len(line_paths) == 1
    assert audio_synth.wav_duration(line_paths[0]) == pytest.approx(16.0, abs=0.4)
    sidecar = json.loads(line_paths[0].with_suffix(".json").read_text(encoding="utf-8"))
    assert sidecar["derived_version"] == music_gen.DERIVED_MUSIC_VERSION
    assert sidecar["song_id"] == "abc123def456"
    assert line_meta[0]["speaker"] == "menolly (song)"


@pytest.mark.parametrize("failure_mode", ["demucs_failed", "no_vocals"])
def test_overlong_cue_separation_failure_is_logged_retryable_and_preserves_raw(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure_mode: str
) -> None:
    import base64
    import wave

    import numpy as np

    from src.data_recovery import OperationalError

    project = _project(tmp_path)
    script = project / "script" / "01-chapter.jsonl"
    script.write_text(json.dumps(SONG_LINE) + "\n", encoding="utf-8")

    sr = 24000
    dur = 30.0
    t = np.arange(round(dur * sr), dtype=np.float32) / sr
    bed = 0.12 * np.sin(2.0 * np.pi * 220.0 * t)
    vocals = np.zeros_like(t)
    vm = (t >= 12.0) & (t < 18.0)
    vocals[vm] = 0.45 * np.sin(2.0 * np.pi * 660.0 * t[vm])
    mix = bed + vocals

    def write_wav(path: Path, samples: np.ndarray) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        pcm = np.round(np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
        with wave.open(str(path), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(sr)
            handle.writeframes(pcm.tobytes())

    raw_song = music_gen.cache_dir(project) / "abc123def456.wav"
    write_wav(raw_song, mix)
    (music_gen.cache_dir(project) / "abc123def456.json").write_text("{}", encoding="utf-8")
    raw_bytes = raw_song.read_bytes()

    silent_wav = tmp_path / "silent.wav"
    write_wav(silent_wav, np.zeros_like(t))
    silent_b64 = base64.b64encode(silent_wav.read_bytes()).decode("ascii")

    good_wav = tmp_path / "good_vocals.wav"
    write_wav(good_wav, vocals)
    good_b64 = base64.b64encode(good_wav.read_bytes()).decode("ascii")

    state = {"attempt": 0}

    class RecoveringDemucs:
        def submit(self, job_type, who=None, why=None, **params):
            state["attempt"] += 1
            return f"demucs-attempt-{state['attempt']}"

        def status(self, job_id):
            if state["attempt"] == 1:
                if failure_mode == "demucs_failed":
                    return {"status": "failed", "error": "demucs worker busy"}
                return {"status": "completed", "result": {"vocals_b64": silent_b64, "duration_seconds": dur}}
            return {"status": "completed", "result": {"vocals_b64": good_b64, "duration_seconds": dur}}

    monkeypatch.setattr(music_gen, "_client", lambda timeout=60: RecoveringDemucs())

    ledger = RecoveryLedger(project)
    with pytest.raises(OperationalError) as caught:
        audio_synth.synthesize_chapter(script, project / "audio", project / "voices", {"narrator", "menolly"}, ledger)
    assert caught.value.status == "song_instrumental_trim_failed"
    # Raw song is intact, no chapter wav published, and retryable error logged.
    assert raw_song.read_bytes() == raw_bytes
    assert not (project / "audio" / "01-chapter.wav").exists()
    assert not list(music_gen.derived_cache_dir(project).glob("*.wav"))
    rows = ledger.entries()
    trim_errors = [r for r in rows if r["code"] == "song_instrumental_trim_failed"]
    assert len(trim_errors) == 1
    assert trim_errors[0]["severity"] == "error"
    assert trim_errors[0]["evidence"]["retryable"] is True
    assert trim_errors[0]["evidence"]["raw_duration_seconds"] == pytest.approx(dur, abs=0.05)

    # Retry succeeds once Demucs returns the real vocal stem — zero YuE2 regeneration needed.
    chapter_wav = audio_synth.synthesize_chapter(
        script, project / "audio", project / "voices", {"narrator", "menolly"}, ledger
    )
    assert chapter_wav.is_file()
    assert audio_synth.wav_duration(chapter_wav) == pytest.approx(16.0, abs=0.4)
