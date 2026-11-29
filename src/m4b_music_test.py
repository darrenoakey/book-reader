"""Tests for duck_mix (sidechain-ducked bed mix) and the m4b marker selection.

Real ffmpeg: the core invariant is that ducking a bed under a voice NEVER
changes the output duration (amix duration=first), so a chapter timeline built
from the voice wav stays valid.
"""

import subprocess
from pathlib import Path

import pytest

from src import m4b_assemble
from src.media_tools import duck_mix, ffmpeg, ffprobe


def _tone(path: Path, seconds: float, freq: int = 440) -> None:
    cmd = [ffmpeg(), "-y", "-f", "lavfi", "-i", f"sine=frequency={freq}:duration={seconds}", "-ar", "24000", "-ac", "1", str(path)]
    r = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr


def _duration(path: Path) -> float:
    out = subprocess.run(
        [ffprobe(), "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return float(out)


# ##################################################################
# duck_mix preserves duration
# the mixed output equals the voice length within 1 ms — timelines untouched.
def test_duck_mix_preserves_duration(tmp_path: Path) -> None:
    voice = tmp_path / "voice.wav"
    bed = tmp_path / "bed.wav"
    out = tmp_path / "mixed.wav"
    _tone(voice, 3.0, freq=440)
    _tone(bed, 5.0, freq=220)  # bed longer than voice; must be trimmed to voice
    duck_mix(voice, bed, out)
    assert abs(_duration(out) - _duration(voice)) <= 0.001


# ##################################################################
# duck_mix is quiet where voice is silent (bed swells) — a smoke check that
# the bed is actually mixed in (output not identical to voice alone).
def test_duck_mix_changes_audio(tmp_path: Path) -> None:
    voice = tmp_path / "voice.wav"
    bed = tmp_path / "bed.wav"
    out = tmp_path / "mixed.wav"
    _tone(voice, 2.0, freq=440)
    _tone(bed, 2.0, freq=220)
    duck_mix(voice, bed, out)
    assert out.read_bytes() != voice.read_bytes()
    assert out.stat().st_size >= 100


# ##################################################################
# marker_path prefers stinger over chime
def test_marker_path_prefers_stinger(tmp_path: Path) -> None:
    audio = tmp_path / "audio"
    audio.mkdir()
    assert m4b_assemble.marker_path(audio) is None
    chime = audio / "chime.wav"
    _tone(chime, 0.5)
    assert m4b_assemble.marker_path(audio) == chime
    stinger = audio / "stinger.wav"
    _tone(stinger, 0.5)
    assert m4b_assemble.marker_path(audio) == stinger


# ##################################################################
# stinger falls back to chime when generation fails
def test_generate_stinger_falls_back_to_chime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src import music_gen

    def boom(*a, **k):
        raise music_gen.MusicGenerationError("arbiter down")

    monkeypatch.setattr(music_gen, "generate", boom)
    result = m4b_assemble.generate_stinger(tmp_path)
    assert result.name == "chime.wav"
    assert result.is_file() and result.stat().st_size >= 100
