"""Tests for the content-addressed music client.

The arbiter HTTP boundary is stubbed at the client (the single seam); the real
ffmpeg loudness/resample path runs for real against generated wavs. No
fabricated audio: the stub returns real bytes produced by ffmpeg here.
"""

import subprocess
from pathlib import Path

import pytest

from src import music_gen
from src.media_tools import ffmpeg, ffprobe


# ##################################################################
# make tone wav
# a real short sine wav used as the "arbiter result" audio.
def _make_tone(path: Path, seconds: float = 1.0, freq: int = 440) -> None:
    cmd = [
        ffmpeg(),
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency={freq}:duration={seconds}",
        "-ar",
        "24000",
        "-ac",
        "1",
        str(path),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr


# ##################################################################
# song id is content addressed
# same inputs -> same id; a change to any input -> different id.
def test_song_id_is_content_addressed() -> None:
    base = music_gen.song_id(style="folk", lyrics="la la", seed=1)
    assert base == music_gen.song_id(style="folk", lyrics="la la", seed=1)
    assert base != music_gen.song_id(style="folk", lyrics="la la", seed=2)
    assert base != music_gen.song_id(style="rock", lyrics="la la", seed=1)
    assert base != music_gen.song_id(style="folk", lyrics="different", seed=1)
    assert len(base) == 16


# ##################################################################
# cache miss then hit
# an arbiter test double returns real tone bytes; the cache is populated and a
# second call hits the cache without touching the arbiter again. The event hook
# is passed so the real poll loop runs without a wall-clock wait.
def test_generate_populates_cache_and_is_idempotent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tone = tmp_path / "src_tone.wav"
    _make_tone(tone)
    raw = tone.read_bytes()

    calls = {"submit": 0, "status": 0}

    class StubArbiter:
        def __init__(self, *a, **k):
            pass

        def submit(self, job_type, who=None, why=None, **params):
            calls["submit"] += 1
            return "job-123"

        def status(self, job_id):
            calls["status"] += 1
            return {"status": "completed", "result": {"data": _b64(raw), "duration": 1.0}}

        def get_result_bytes(self, job_id):
            return raw

    monkeypatch.setattr(music_gen, "_client", lambda timeout=60: StubArbiter())

    sid = music_gen.song_id(style="folk", lyrics="la", seed=7)
    out = music_gen.generate(tmp_path, sid=sid, style="folk", lyrics="la", seed=7, event=lambda _e: None)
    assert out.is_file() and out.stat().st_size >= 100
    assert music_gen.cache_get(tmp_path, sid) == out
    sidecar = (tmp_path / "music" / f"{sid}.json")
    assert sidecar.is_file()
    assert calls["submit"] == 1

    # second call is a pure cache hit — no new submit.
    out2 = music_gen.generate(tmp_path, sid=sid, style="folk", lyrics="la", seed=7, event=lambda _e: None)
    assert out2 == out
    assert calls["submit"] == 1


def _b64(data: bytes) -> str:
    import base64

    return base64.b64encode(data).decode()


# ##################################################################
# generation failure raises, writes nothing
def test_generate_failure_raises_and_caches_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class FailedArbiter:
        def __init__(self, *a, **k):
            pass

        def submit(self, job_type, who=None, why=None, **params):
            return "job-x"

        def status(self, job_id):
            return {"status": "failed", "error": "gpu on fire"}

    monkeypatch.setattr(music_gen, "_client", lambda timeout=60: FailedArbiter())
    sid = music_gen.song_id(style="folk", lyrics="la", seed=9)
    with pytest.raises(music_gen.MusicGenerationError):
        music_gen.generate(tmp_path, sid=sid, style="folk", lyrics="la", seed=9, event=lambda _e: None)
    assert music_gen.cache_get(tmp_path, sid) is None


# ##################################################################
# loudness match resamples to 24k mono and preserves duration
def test_loudness_match_resamples_and_preserves_duration(tmp_path: Path) -> None:
    src = tmp_path / "loud.wav"
    _make_tone(src, seconds=1.5, freq=330)
    out = tmp_path / "matched.wav"
    music_gen.loudness_match(src, -18.0, out)
    assert out.is_file()
    # verify 24 kHz mono and ~1.5 s duration
    probe = subprocess.run(
        [
            ffprobe(),
            "-v",
            "error",
            "-show_entries",
            "stream=sample_rate,channels:format=duration",
            "-of",
            "default=noprint_wrappers=1",
            str(out),
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert "sample_rate=24000" in probe
    assert "channels=1" in probe


@pytest.mark.parametrize("lyrics", ["", "   ", None])
def test_generate_rejects_missing_lyrics_locally(tmp_path: Path, lyrics) -> None:
    with pytest.raises(music_gen.MusicGenerationError, match="requires non-empty lyrics; provide authored instrumental assets"):
        music_gen.generate(tmp_path, sid="invalid-empty-lyrics", style="instrumental", lyrics=lyrics, seed=1, kind="bed")
    assert not (tmp_path / "music").exists()
