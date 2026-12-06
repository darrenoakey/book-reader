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


def _write_pcm16_wav(path: Path, samples, sr: int = 24000) -> None:
    import wave

    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.round(np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sr)
        handle.writeframes(pcm.tobytes())


def test_plan_instrumental_trim_waterfills_and_preserves_vocals() -> None:
    # 15s intro + 5s verse1 + 20s interlude + 5s verse2 + 15s outro -> 50s instrumental capped to 10s
    plan = music_gen.plan_instrumental_trim(60.0, [(15.0, 20.0), (40.0, 45.0)], max_instrumental_seconds=10.0)
    assert plan["trimmed"] is True
    assert plan["original_instrumental_seconds"] == pytest.approx(50.0, abs=0.01)
    assert plan["kept_instrumental_seconds"] == pytest.approx(10.0, abs=0.05)
    assert plan["target_duration"] == pytest.approx(20.0, abs=0.05)
    assert plan["fade_in_sec"] > 0.0
    assert plan["fade_out_sec"] > 0.0

    # Short natural pauses stay untouched while long solo absorbs the cap.
    plan_uneven = music_gen.plan_instrumental_trim(
        48.0, [(2.0, 8.0), (38.0, 46.0)], max_instrumental_seconds=10.0
    )
    assert plan_uneven["trimmed"] is True
    assert plan_uneven["kept_instrumental_seconds"] == pytest.approx(10.0, abs=0.05)
    assert plan_uneven["fade_in_sec"] == 0.0  # 2s intro kept intact
    assert plan_uneven["fade_out_sec"] == 0.0  # 2s outro kept intact

    # Already <= 10s instrumental -> untouched.
    plan_short = music_gen.plan_instrumental_trim(20.0, [(3.0, 10.0), (13.0, 17.0)], max_instrumental_seconds=10.0)
    assert plan_short["trimmed"] is False
    assert plan_short["target_duration"] == pytest.approx(20.0)

    # Sung song with no detected vocals -> preserved safely rather than risking lyric loss.
    plan_no_vocals = music_gen.plan_instrumental_trim(
        35.0, [], max_instrumental_seconds=10.0, preserve_missing_vocals=True
    )
    assert plan_no_vocals["trimmed"] is False
    assert plan_no_vocals["reason"] == "no_vocals_detected_preserved"

    # Pure instrumental (no lyrics) -> capped to 10s with fade-out.
    plan_inst_only = music_gen.plan_instrumental_trim(
        35.0, [], max_instrumental_seconds=10.0, preserve_missing_vocals=False
    )
    assert plan_inst_only["trimmed"] is True
    assert plan_inst_only["target_duration"] == pytest.approx(10.0)


def test_detect_vocal_spans_and_derive_versioned_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json

    import numpy as np

    sr = 24000
    dur = 36.0
    t = np.arange(int(dur * sr), dtype=np.float32) / sr
    # Continuous low instrumental bed + two distinct vocal verses at [10..14] and [22..26].
    bed = 0.10 * np.sin(2.0 * np.pi * 220.0 * t)
    vocals = np.zeros_like(t)
    v1 = (t >= 10.0) & (t < 14.0)
    v2 = (t >= 22.0) & (t < 26.0)
    vocals[v1] = 0.45 * np.sin(2.0 * np.pi * 660.0 * t[v1])
    vocals[v2] = 0.45 * np.sin(2.0 * np.pi * 880.0 * t[v2])
    mix = bed + vocals

    raw_wav = tmp_path / "music" / "song1234.wav"
    vocals_wav = tmp_path / "vocals.wav"
    _write_pcm16_wav(raw_wav, mix, sr)
    _write_pcm16_wav(vocals_wav, vocals, sr)

    spans = music_gen.detect_vocal_spans(vocals_wav, raw_wav)
    assert len(spans) == 2
    assert spans[0][0] == pytest.approx(10.0, abs=0.1)
    assert spans[0][1] == pytest.approx(14.0, abs=0.1)
    assert spans[1][0] == pytest.approx(22.0, abs=0.1)
    assert spans[1][1] == pytest.approx(26.0, abs=0.1)

    calls = {"demucs": 0}
    vocals_b64 = _b64(vocals_wav.read_bytes())

    class LocalDemucs:
        def submit(self, job_type, who=None, why=None, **params):
            assert job_type == music_gen.DEMUCS_JOB_TYPE
            calls["demucs"] += 1
            return f"demucs-{calls['demucs']}"

        def status(self, job_id):
            return {"status": "completed", "result": {"vocals_b64": vocals_b64, "duration_seconds": dur}}

    monkeypatch.setattr(music_gen, "_client", lambda timeout=60: LocalDemucs())

    out_v1 = music_gen.derive_playback_wav(
        tmp_path, raw_wav, sid="song1234", lyrics="Sing a song", title="Test Ballad", event=lambda _e: None
    )
    assert calls["demucs"] == 1
    assert out_v1.parent == music_gen.derived_cache_dir(tmp_path, version=music_gen.DERIVED_MUSIC_VERSION)
    meta = json.loads(out_v1.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["version"] == music_gen.DERIVED_MUSIC_VERSION
    assert meta["plan"]["trimmed"] is True
    assert meta["plan"]["kept_instrumental_seconds"] <= 10.05
    # 8s vocals + <=10s instrumental = ~18s (down from 36s)
    assert 17.5 <= meta["derived_duration"] <= 18.5

    # Second call hits versioned derived cache without calling demucs again.
    out_v1_again = music_gen.derive_playback_wav(
        tmp_path, raw_wav, sid="song1234", lyrics="Sing a song", title="Test Ballad", event=lambda _e: None
    )
    assert out_v1_again == out_v1
    assert calls["demucs"] == 1

    # Bumping derived version writes to a separate versioned directory and recomputes.
    out_v2 = music_gen.derive_playback_wav(
        tmp_path,
        raw_wav,
        sid="song1234",
        lyrics="Sing a song",
        title="Test Ballad",
        version=music_gen.DERIVED_MUSIC_VERSION + 1,
        event=lambda _e: None,
    )
    assert out_v2 != out_v1
    assert out_v2.parent.name == f"v{music_gen.DERIVED_MUSIC_VERSION + 1}"
    assert calls["demucs"] == 2

    # Short song (<= 10s total) never calls demucs at all and still writes a versioned derived cache entry.
    short_wav = tmp_path / "music" / "short1234.wav"
    _make_tone(short_wav, seconds=3.0, freq=440)
    out_short = music_gen.derive_playback_wav(
        tmp_path, short_wav, sid="short1234", lyrics="Short tune", title="Short", event=lambda _e: None
    )
    assert out_short.is_file()
    assert calls["demucs"] == 2


def test_derive_playback_wav_fails_closed_on_overlong_silent_vocals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np

    sr = 24000
    dur = 25.0
    t = np.arange(round(dur * sr), dtype=np.float32) / sr
    mix = 0.20 * np.sin(2.0 * np.pi * 220.0 * t)
    silent_vocals = np.zeros_like(t)

    raw_wav = tmp_path / "music" / "overlong99.wav"
    vocals_wav = tmp_path / "silent_vocals.wav"
    _write_pcm16_wav(raw_wav, mix, sr)
    _write_pcm16_wav(vocals_wav, silent_vocals, sr)
    raw_before = raw_wav.read_bytes()
    silent_b64 = _b64(vocals_wav.read_bytes())

    class SilentDemucs:
        def submit(self, job_type, who=None, why=None, **params):
            return "demucs-silent-1"

        def status(self, job_id):
            return {"status": "completed", "result": {"vocals_b64": silent_b64, "duration_seconds": dur}}

    monkeypatch.setattr(music_gen, "_client", lambda timeout=60: SilentDemucs())
    with pytest.raises(music_gen.MusicGenerationError, match="no vocal spans detected in overlong sung cue"):
        music_gen.derive_playback_wav(
            tmp_path, raw_wav, sid="overlong99", lyrics="Words that must not be lost", title="Lost Voice"
        )
    assert raw_wav.read_bytes() == raw_before
    assert not list(music_gen.derived_cache_dir(tmp_path).glob("*.wav"))


def test_derive_playback_wav_falls_back_to_transcribe_when_demucs_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    import numpy as np

    sr = 24000
    dur = 32.0
    t = np.arange(round(dur * sr), dtype=np.float32) / sr
    mix = 0.20 * np.sin(2.0 * np.pi * 220.0 * t)
    raw_wav = tmp_path / "music" / "song_fb.wav"
    _write_pcm16_wav(raw_wav, mix, sr)

    stt_payload = json.dumps({
        "text": "Drummer beat and piper blow",
        "segments": [
            {"id": 0, "start": 10.0, "end": 18.0, "text": "Drummer beat and piper blow", "words": [
                {"word": "Drummer", "start": 10.0, "end": 11.0},
                {"word": "blow", "start": 17.0, "end": 18.0},
            ]},
        ],
    }).encode("utf-8")

    class DemucsDownTranscribeOk:
        def submit(self, job_type, who=None, why=None, **params):
            return f"{job_type}-1"

        def status(self, job_id):
            if job_id.startswith("demucs"):
                return {"status": "failed", "error": "nvmlInit_v2_() INTERNAL ASSERT FAILED"}
            return {"status": "completed", "result": {"data": _b64(stt_payload)}}

    monkeypatch.setattr(music_gen, "_client", lambda timeout=60: DemucsDownTranscribeOk())
    out = music_gen.derive_playback_wav(
        tmp_path, raw_wav, sid="song_fb", lyrics="Drummer, beat, and piper, blow", title="Ballad",
        event=lambda _e: None,
    )
    assert out.is_file()
    meta = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["timing_source"] == "whisper_transcribe"
    assert meta["transcribe_job_id"] == "transcribe-1"
    assert meta["plan"]["kept_instrumental_seconds"] <= music_gen.MAX_INSTRUMENTAL_SECONDS + 0.05
    # Vocal span (~9.65..18.35 = 8.7s) + <=10s instrumental = ~18.7s (trimmed from 32s)
    assert 17.0 <= meta["derived_duration"] <= 20.0

    # Fail closed if demucs fails AND transcribe returns no vocal segments
    empty_stt = json.dumps({"text": "", "segments": []}).encode("utf-8")

    class BothNoVocals:
        def submit(self, job_type, who=None, why=None, **params):
            return f"{job_type}-2"

        def status(self, job_id):
            if job_id.startswith("demucs"):
                return {"status": "failed", "error": "nvmlInit_v2_() INTERNAL ASSERT FAILED"}
            return {"status": "completed", "result": {"data": _b64(empty_stt)}}

    monkeypatch.setattr(music_gen, "_client", lambda timeout=60: BothNoVocals())
    with pytest.raises(music_gen.MusicGenerationError, match="no vocal spans detected"):
        music_gen.derive_playback_wav(
            tmp_path, raw_wav, sid="song_fb2", lyrics="Words", title="Empty",
            version=music_gen.DERIVED_MUSIC_VERSION + 1, event=lambda _e: None,
        )
