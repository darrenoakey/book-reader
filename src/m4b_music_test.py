"""Tests for duck_mix (sidechain-ducked bed mix) and the m4b marker selection.

Real ffmpeg: the core invariant is that ducking a bed under a voice NEVER
changes the output duration (amix duration=first), so a chapter timeline built
from the voice wav stays valid.
"""

import hashlib
import json
import subprocess
import wave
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


def _asset(path: Path, project: Path) -> dict[str, str]:
    return {"path": str(path.relative_to(project)), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _manifest(project: Path, **assets: dict[str, str]) -> None:
    fallback = next(iter(assets.values()))
    records = {"intro_bed": fallback.copy(), "chapter_marker": fallback.copy(), **assets}
    (project / "music_assets.json").write_text(json.dumps({"version": 1, **records}))


def test_authored_intro_mix_is_idempotent(tmp_path: Path) -> None:
    audio = tmp_path / "audio"
    audio.mkdir()
    intro = audio / "00-intro.wav"
    bed = tmp_path / "authored-bed.wav"
    _tone(intro, 2.0, 440)
    with wave.open(str(intro), "rb") as source:
        params = source.getparams()
        samples = source.readframes(47999)
    with wave.open(str(intro), "wb") as target:
        target.setparams(params)
        target.writeframes(samples)
    chapter = audio / "01-chapter.wav"
    _tone(chapter, 1.0, 550)
    chapter_bytes = chapter.read_bytes()
    _tone(bed, 3.0, 220)
    original = intro.read_bytes()
    _manifest(tmp_path, intro_bed=_asset(bed, tmp_path))

    m4b_assemble.apply_intro_bed(tmp_path)
    mixed = intro.read_bytes()
    receipt = tmp_path / "intro_bed_receipt.json"
    assert mixed != original
    with wave.open(str(intro), "rb") as mixed_wav:
        assert mixed_wav.getnframes() == 47999
    assert chapter.read_bytes() == chapter_bytes
    assert receipt.is_file()
    receipt_bytes = receipt.read_bytes()
    m4b_assemble.apply_intro_bed(tmp_path)
    assert intro.read_bytes() == mixed
    assert receipt.read_bytes() == receipt_bytes
    assert chapter.read_bytes() == chapter_bytes

    _tone(bed, 3.0, 330)
    _manifest(tmp_path, intro_bed=_asset(bed, tmp_path))
    with pytest.raises((ValueError, RuntimeError)):
        m4b_assemble.apply_intro_bed(tmp_path)
    assert intro.read_bytes() == mixed
    assert receipt.read_bytes() == receipt_bytes
    assert chapter.read_bytes() == chapter_bytes


def test_authored_marker_selected_and_idempotent(tmp_path: Path) -> None:
    marker = tmp_path / "authored-marker.wav"
    _tone(marker, 0.7, 660)
    _manifest(tmp_path, chapter_marker=_asset(marker, tmp_path))
    selected = m4b_assemble.generate_stinger(tmp_path)
    assert selected.is_file()
    assert abs(_duration(selected) - 0.7) <= 0.01
    before = selected.read_bytes()
    assert m4b_assemble.generate_stinger(tmp_path).read_bytes() == before


def test_assembly_uses_authored_marker_instead_of_stale_stinger(tmp_path: Path) -> None:
    audio = tmp_path / "audio"
    audio.mkdir()
    _tone(audio / "01-chapter.wav", 1.0, 440)
    _tone(audio / "01-chapter.announce.wav", 0.3, 550)
    _tone(audio / "stinger.wav", 4.0, 330)
    marker = tmp_path / "marker.wav"
    _tone(marker, 0.7, 660)
    _manifest(tmp_path, chapter_marker=_asset(marker, tmp_path))

    result = m4b_assemble.assemble_m4b(tmp_path, "Test", "Author", generate_music_assets=False)
    expected = (0.7 + 0.3 + 1.0 + m4b_assemble.PAUSE_AFTER_CHIME_SEC
                + m4b_assemble.PAUSE_AFTER_ANNOUNCEMENT_SEC + m4b_assemble.PAUSE_BETWEEN_CHAPTERS_SEC)
    assert abs(_duration(result) - expected) < 0.15


@pytest.mark.parametrize("problem", ["missing", "digest", "traversal", "version"])
def test_invalid_authored_intro_fails_closed(tmp_path: Path, problem: str) -> None:
    audio = tmp_path / "audio"
    audio.mkdir()
    intro = audio / "00-intro.wav"
    bed = tmp_path / "bed.wav"
    _tone(intro, 1.0)
    _tone(bed, 1.0, 220)
    original = intro.read_bytes()
    asset = _asset(bed, tmp_path)
    if problem == "missing":
        bed.unlink()
    elif problem == "digest":
        asset["sha256"] = "0" * 64
    elif problem == "traversal":
        asset["path"] = "../outside.wav"
    _manifest(tmp_path, intro_bed=asset)
    if problem == "version":
        (tmp_path / "music_assets.json").write_text(json.dumps({"version": 2, "intro_bed": asset, "chapter_marker": asset}))
    with pytest.raises((ValueError, RuntimeError)):
        m4b_assemble.apply_intro_bed(tmp_path)
    assert intro.read_bytes() == original
    assert not (tmp_path / "intro_bed_receipt.json").exists()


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
def test_generate_stinger_uses_real_chime_when_lyrics_are_missing(tmp_path: Path) -> None:
    # The deployed YuE2 contract rejects empty lyrics locally, before submission.
    # Exercise that real validation error and the real ffmpeg chime path.
    result = m4b_assemble.generate_stinger(tmp_path)
    assert result.name == "chime.wav"
    assert result.is_file() and result.stat().st_size >= 100


def test_authored_assembly_cache_binds_real_inputs(tmp_path: Path) -> None:
    audio = tmp_path / "audio"
    audio.mkdir()
    intro = audio / "00-intro.wav"
    chapter = audio / "01-chapter.wav"
    bed = tmp_path / "bed.wav"
    marker = tmp_path / "marker.wav"
    for path, frequency in ((intro, 440), (chapter, 550), (bed, 220), (marker, 660)):
        _tone(path, 0.25, frequency)
    _manifest(tmp_path, intro_bed=_asset(bed, tmp_path), chapter_marker=_asset(marker, tmp_path))
    result = m4b_assemble.assemble_m4b(tmp_path, "Test", "Author")
    original, mtime = result.read_bytes(), result.stat().st_mtime_ns
    assert m4b_assemble.assemble_m4b(tmp_path, "Test", "Author") == result
    assert result.read_bytes() == original
    assert result.stat().st_mtime_ns == mtime
    _tone(chapter, 0.35, 770)
    m4b_assemble.assemble_m4b(tmp_path, "Test", "Author")
    assert result.read_bytes() != original
    bed.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="hash mismatch"):
        m4b_assemble.assemble_m4b(tmp_path, "Test", "Author")
    (tmp_path / "music_assets.json").unlink()
    with pytest.raises(ValueError, match="manifest missing"):
        m4b_assemble.assemble_m4b(tmp_path, "Test", "Author")


def test_authored_manifest_symlink_cannot_escape(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    external = tmp_path / "manifest.json"
    external.write_text('{}')
    (project / "music_assets.json").symlink_to(external)
    with pytest.raises(ValueError, match="manifest escapes"):
        m4b_assemble.generate_stinger(project)


def test_authored_assembly_cache_invalidates_on_timeline_change(tmp_path: Path) -> None:
    audio = tmp_path / "audio"
    audio.mkdir()
    chapter = audio / "01-chapter_1.wav"
    announce = audio / "01-chapter_1.announce.wav"
    bed = tmp_path / "bed.wav"
    marker = tmp_path / "marker.wav"
    _tone(chapter, 1.5, 550)
    _tone(announce, 0.5, 440)
    _tone(bed, 0.5, 220)
    _tone(marker, 0.3, 660)
    _manifest(tmp_path, intro_bed=_asset(bed, tmp_path), chapter_marker=_asset(marker, tmp_path))
    result = m4b_assemble.assemble_m4b(tmp_path, "Test", "Author")
    untrimmed_dur = _duration(result)
    # Adding a verified duplicate-opening timeline must invalidate the authored M4B cache and trim.
    (audio / "01-chapter_1.timeline.json").write_text(
        json.dumps(
            {
                "chapter": "01-chapter_1",
                "lines": [
                    {"index": 0, "speaker": "narrator", "text": "Chapter 1", "start": 0.0, "end": 0.6},
                    {"index": 1, "speaker": "narrator", "text": "Body line.", "start": 0.6, "end": 1.5},
                ],
            }
        ),
        encoding="utf-8",
    )
    m4b_assemble.assemble_m4b(tmp_path, "Test", "Author")
    trimmed_dur = _duration(result)
    assert untrimmed_dur - trimmed_dur == pytest.approx(0.6, abs=0.1)
