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
