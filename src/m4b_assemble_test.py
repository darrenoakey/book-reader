import json
import subprocess
import tempfile
from pathlib import Path

import pytest

from src.m4b_assemble import (
    _announcement_text,
    assemble_m4b,
    duplicate_opening_trim_seconds,
    generate_all_announcements,
    generate_chime,
    generate_silence,
    get_audio_duration,
    number_duplicate_titles,
)


# ##################################################################
# create test audio
# generate a short audio file with ffmpeg
def create_test_audio(output_path: Path, duration_sec: float = 0.5) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=440:duration={duration_sec}",
        str(output_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg test audio failed: {result.stderr}")


# ##################################################################
# test get audio duration
# verify duration extraction works
def test_get_audio_duration() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        audio_path = tmpdir / "test.wav"
        create_test_audio(audio_path, 1.0)
        duration = get_audio_duration(audio_path)
        assert 0.9 < duration < 1.1


# ##################################################################
# test generate silence
# verify silence generation works
def test_generate_silence() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        silence_path = tmpdir / "silence.wav"
        generate_silence(0.5, silence_path)
        assert silence_path.exists()
        duration = get_audio_duration(silence_path)
        assert 0.4 < duration < 0.6


# ##################################################################
# test assemble m4b real
# creates an actual m4b file from per-chapter audio files
def test_assemble_m4b_real() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        output_dir = tmpdir / "test_book"
        audio_dir = output_dir / "audio"
        audio_dir.mkdir(parents=True)
        create_test_audio(audio_dir / "00-intro.wav", 0.5)
        create_test_audio(audio_dir / "01-chapter_one.wav", 1.0)
        m4b_path = assemble_m4b(output_dir, "Test Book", "Test Author")
        assert m4b_path.exists()
        assert m4b_path.suffix == ".m4b"
        assert m4b_path.stat().st_size > 1000
        cmd = ["ffprobe", "-v", "error", "-show_chapters", "-of", "json", str(m4b_path)]
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert result.returncode == 0


# ##################################################################
# test assemble m4b idempotent
# verify existing m4b is not overwritten
def test_assemble_m4b_idempotent() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        output_dir = tmpdir / "test_book"
        audio_dir = output_dir / "audio"
        audio_dir.mkdir(parents=True)
        create_test_audio(audio_dir / "00-intro.wav", 0.5)
        existing = output_dir / "test_book.m4b"
        existing.write_text("PRESERVED")
        assemble_m4b(output_dir, "Test", "Author")
        assert existing.read_text() == "PRESERVED"


# ##################################################################
# create test jpeg
# use ffmpeg to generate a small valid JPEG for testing
def create_test_jpeg(output_path: Path) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=red:s=1x1:d=1",
        "-frames:v",
        "1",
        str(output_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg jpeg creation failed: {result.stderr}")


# ##################################################################
# test number duplicate titles
# verify duplicate titles get numbered
def test_number_duplicate_titles() -> None:
    chapters = [
        {"title": "Intro", "start": 0, "end": 1},
        {"title": "Interlude", "start": 1, "end": 2},
        {"title": "Chapter One", "start": 2, "end": 3},
        {"title": "Interlude", "start": 3, "end": 4},
        {"title": "Chapter Two", "start": 4, "end": 5},
        {"title": "Interlude", "start": 5, "end": 6},
    ]
    number_duplicate_titles(chapters)
    titles = [ch["title"] for ch in chapters]
    assert titles == ["Intro", "Interlude 1", "Chapter One", "Interlude 2", "Chapter Two", "Interlude 3"]


# ##################################################################
# test number duplicate titles no duplicates
# verify unique titles are unchanged
def test_number_duplicate_titles_no_duplicates() -> None:
    chapters = [
        {"title": "Intro", "start": 0, "end": 1},
        {"title": "Chapter One", "start": 1, "end": 2},
        {"title": "Chapter Two", "start": 2, "end": 3},
    ]
    number_duplicate_titles(chapters)
    titles = [ch["title"] for ch in chapters]
    assert titles == ["Intro", "Chapter One", "Chapter Two"]


# ##################################################################
# test assemble m4b with duplicate titles
# verify duplicate chapter titles get numbered in the m4b
def test_assemble_m4b_with_duplicate_titles() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        output_dir = tmpdir / "test_book"
        audio_dir = output_dir / "audio"
        audio_dir.mkdir(parents=True)
        create_test_audio(audio_dir / "00-interlude.wav", 0.5)
        create_test_audio(audio_dir / "01-chapter_one.wav", 0.5)
        create_test_audio(audio_dir / "02-interlude.wav", 0.5)
        m4b_path = assemble_m4b(output_dir, "Test Book", "Test Author")
        assert m4b_path.exists()
        cmd = ["ffprobe", "-v", "error", "-show_chapters", "-of", "json", str(m4b_path)]
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert result.returncode == 0
        chapters = json.loads(result.stdout)["chapters"]
        titles = [ch["tags"]["title"] for ch in chapters]
        assert titles == ["Interlude 1", "Chapter One", "Interlude 2"]


# ##################################################################
# test assemble m4b with cover
# verify cover image is embedded in m4b
def test_assemble_m4b_with_cover() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        output_dir = tmpdir / "test_book"
        audio_dir = output_dir / "audio"
        audio_dir.mkdir(parents=True)
        create_test_audio(audio_dir / "00-intro.wav", 0.5)
        create_test_audio(audio_dir / "01-chapter_one.wav", 0.5)
        create_test_jpeg(output_dir / "cover.jpeg")
        m4b_path = assemble_m4b(output_dir, "Test Book", "Test Author")
        assert m4b_path.exists()
        cmd = ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(m4b_path)]
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert result.returncode == 0
        streams = json.loads(result.stdout)["streams"]
        video_streams = [s for s in streams if s["codec_type"] == "video"]
        assert len(video_streams) == 1
        assert video_streams[0]["disposition"]["attached_pic"] == 1


# ##################################################################
# test generate chime
# verify chime generation creates a valid audio file
def test_generate_chime() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        chime_path = tmpdir / "chime.wav"
        generate_chime(chime_path)
        assert chime_path.exists()
        duration = get_audio_duration(chime_path)
        assert 0.3 < duration < 1.0


# ##################################################################
# test generate chime idempotent
# verify existing chime is not overwritten
def test_generate_chime_idempotent() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        chime_path = tmpdir / "chime.wav"
        chime_path.write_bytes(b"PRESERVED")
        generate_chime(chime_path)
        assert chime_path.read_bytes() == b"PRESERVED"


def test_announcement_text_always_preserves_full_book_and_chapter(tmp_path: Path) -> None:
    chapter = tmp_path / "01-chapter_1.wav"
    timeline = chapter.with_suffix(".timeline.json")
    assert _announcement_text("Dragonsong", "Chapter 1", chapter) == "Dragonsong. Chapter 1."
    line = {"index": 0, "speaker": "narrator", "text": "Chapter 1\n\n", "start": 0.0, "end": 1.0}
    timeline.write_text(json.dumps({"chapter": chapter.stem, "lines": [line]}), encoding="utf-8")
    assert _announcement_text("Dragonsong", "Chapter 1", chapter) == "Dragonsong. Chapter 1."


def test_duplicate_opening_trim_only_verified_structural_heading(tmp_path: Path) -> None:
    chapter = tmp_path / "01-chapter_1.wav"
    create_test_audio(chapter, 2.0)
    timeline = chapter.with_suffix(".timeline.json")
    # Missing timeline cannot verify a duplicate opening.
    assert duplicate_opening_trim_seconds(chapter, "Chapter 1") == 0.0

    def write_lines(lines: list[dict]) -> None:
        timeline.write_text(json.dumps({"chapter": chapter.stem, "lines": lines}), encoding="utf-8")

    # Verified duplicate structural openings: exact, Roman numeral, number word, bare matching number.
    for heading in ("Chapter 1\n\n", "CHAPTER 1.", "Chapter One", "CHAPTER I", "1"):
        write_lines(
            [
                {"index": 0, "speaker": "narrator", "text": heading, "start": 0.0, "end": 0.75},
                {"index": 1, "speaker": "narrator", "text": "The sea wind rose.", "start": 0.75, "end": 2.0},
            ]
        )
        assert duplicate_opening_trim_seconds(chapter, "Chapter 1") == pytest.approx(0.75)

    # Non-duplicate openings MUST NOT be suppressed: subtitles, prose, wrong number, character speech.
    for preserved in (
        "Chapter 1: The Gathering Storm",
        "Chapter 1 began on a cold morning.",
        "Chapter 2",
        "Part 1",
        "The sea wind rose.",
    ):
        write_lines(
            [
                {"index": 0, "speaker": "narrator", "text": preserved, "start": 0.0, "end": 0.75},
                {"index": 1, "speaker": "narrator", "text": "Next line.", "start": 0.75, "end": 2.0},
            ]
        )
        assert duplicate_opening_trim_seconds(chapter, "Chapter 1") == 0.0

    # Character dialogue matching the heading text is NOT a structural narrator opening.
    write_lines(
        [
            {"index": 0, "speaker": "menolly", "text": "Chapter 1", "start": 0.0, "end": 0.75},
            {"index": 1, "speaker": "narrator", "text": "She read aloud.", "start": 0.75, "end": 2.0},
        ]
    )
    assert duplicate_opening_trim_seconds(chapter, "Chapter 1") == 0.0

    # Single-line chapter or duration-mismatched timeline is never trimmed.
    write_lines([{"index": 0, "speaker": "narrator", "text": "Chapter 1", "start": 0.0, "end": 2.0}])
    assert duplicate_opening_trim_seconds(chapter, "Chapter 1") == 0.0
    write_lines(
        [
            {"index": 0, "speaker": "narrator", "text": "Chapter 1", "start": 0.0, "end": 0.75},
            {"index": 1, "speaker": "narrator", "text": "Body.", "start": 0.75, "end": 5.0},
        ]
    )
    assert duplicate_opening_trim_seconds(chapter, "Chapter 1") == 0.0

    # Intro chapter is never trimmed.
    intro = tmp_path / "00-intro.wav"
    create_test_audio(intro, 2.0)
    intro.with_suffix(".timeline.json").write_text(
        json.dumps(
            {
                "chapter": intro.stem,
                "lines": [
                    {"index": 0, "speaker": "narrator", "text": "Intro", "start": 0.0, "end": 0.5},
                    {"index": 1, "speaker": "narrator", "text": "Welcome.", "start": 0.5, "end": 2.0},
                ],
            }
        ),
        encoding="utf-8",
    )
    assert duplicate_opening_trim_seconds(intro, "Intro") == 0.0


@pytest.mark.parametrize("content", ["{", "{}", '{"chapter":"01-chapter_1","lines":[{}]}'])
def test_duplicate_opening_rejects_malformed_timeline(tmp_path: Path, content: str) -> None:
    chapter = tmp_path / "01-chapter_1.wav"
    create_test_audio(chapter, 2.0)
    chapter.with_suffix(".timeline.json").write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid chapter timeline"):
        duplicate_opening_trim_seconds(chapter, "Chapter 1")


def test_generate_all_announcements_replaces_stale_short_announcement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src import tts_engine

    audio_dir = tmp_path / "audio"
    audio_dir.mkdir(parents=True)
    chapter = audio_dir / "01-chapter_1.wav"
    create_test_audio(chapter, 2.0)
    # Legacy announcement wav without sidecar (e.g. old truncated "<Title>.") must be refreshed.
    stale = audio_dir / "01-chapter_1.announce.wav"
    create_test_audio(stale, 0.4)

    synthesized: list[dict] = []

    def synth(jobs: list[dict], _output_dir: Path) -> None:
        for job in jobs:
            synthesized.append(job)
            create_test_audio(Path(job["output_path"]), 0.9)

    monkeypatch.setattr(tts_engine, "voices_ready", lambda _d: True)
    monkeypatch.setattr(tts_engine, "engine_name", lambda *_args: "test-tts")
    monkeypatch.setattr(tts_engine, "synthesize_jobs", synth)

    generate_all_announcements(tmp_path, "Dragonsong", [chapter])
    assert len(synthesized) == 1
    assert synthesized[0]["text"] == "Dragonsong. Chapter 1."
    sidecar = json.loads(stale.with_suffix(".json").read_text(encoding="utf-8"))
    assert sidecar["text"] == "Dragonsong. Chapter 1."

    # Second call is a verified cache hit — zero re-synthesis.
    generate_all_announcements(tmp_path, "Dragonsong", [chapter])
    assert len(synthesized) == 1


def test_assembled_synthetic_chapter_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """End-to-end synthetic chapter: full book+chapter intro, verified duplicate opening
    suppressed only where appropriate, non-duplicate subtitle preserved, embedded song
    capped to <=10 s combined instrumental while preserving all vocal lyric bands, and
    audiobook_verify passes on the assembled M4B."""
    import base64
    import wave
    from types import SimpleNamespace

    import numpy as np

    from src import audio_synth, m4b_assemble, music_gen, tts_engine
    from src.audiobook_verify import (
        expectation_from_audio,
        verify_audiobook,
        write_manifest,
    )

    project = tmp_path / "synthetic_book"
    (project / "script").mkdir(parents=True)
    (project / "audio").mkdir(parents=True)
    (project / "voices").mkdir(parents=True)

    # Create square cover art meeting audiobook_verify minimum size.
    from PIL import Image

    cover_path = project / "audiobook_cover.jpg"
    Image.new("RGB", (1400, 1400), (40, 80, 130)).save(cover_path, format="JPEG", quality=90)

    # Build a 40s synthetic song:
    #   0-12s instrumental intro (220 Hz)
    #   12-16s sung verse 1 (660 Hz vocal + 220 Hz bed)
    #   16-28s instrumental interlude (220 Hz)
    #   28-32s sung verse 2 (880 Hz vocal + 220 Hz bed)
    #   32-44s instrumental outro (220 Hz)
    sr = 24000
    total_s = 44.0
    t = np.arange(int(total_s * sr), dtype=np.float32) / sr
    bed = 0.12 * np.sin(2.0 * np.pi * 220.0 * t)
    vocals = np.zeros_like(t)
    v1_mask = (t >= 12.0) & (t < 16.0)
    v2_mask = (t >= 28.0) & (t < 32.0)
    vocals[v1_mask] = 0.45 * np.sin(2.0 * np.pi * 660.0 * t[v1_mask])
    vocals[v2_mask] = 0.45 * np.sin(2.0 * np.pi * 880.0 * t[v2_mask])
    mix = bed + vocals

    def write_wav(path: Path, samples: np.ndarray) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        pcm = np.round(np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
        with wave.open(str(path), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(sr)
            handle.writeframes(pcm.tobytes())

    song_lyrics = "Line one of the ballad\nLine two of the ballad\nLine three of the ballad\nLine four of the ballad"
    sid = music_gen.song_id(style="folk harp ballad", lyrics=song_lyrics, seed=42001, kind="song")
    raw_song = music_gen.cache_dir(project) / f"{sid}.wav"
    write_wav(raw_song, mix)
    (music_gen.cache_dir(project) / f"{sid}.json").write_text(
        json.dumps({"song_id": sid, "duration": total_s, "lyrics": song_lyrics}),
        encoding="utf-8",
    )
    vocals_stem = tmp_path / "vocals_stem.wav"
    write_wav(vocals_stem, vocals)
    vocals_b64 = base64.b64encode(vocals_stem.read_bytes()).decode("ascii")

    demucs_calls = {"count": 0}

    class LocalDemucsClient:
        def submit(self, job_type, who=None, why=None, **params):
            assert job_type == music_gen.DEMUCS_JOB_TYPE
            demucs_calls["count"] += 1
            return "demucs-job-1"

        def status(self, job_id):
            return {"status": "completed", "result": {"vocals_b64": vocals_b64, "duration_seconds": total_s}}

    monkeypatch.setattr(music_gen, "_client", lambda timeout=60: LocalDemucsClient())

    # Chapter 1 has a verified duplicate structural opening ("Chapter 1") + the 44s song + narration.
    ch1_script = project / "script" / "01-chapter_1.jsonl"
    ch1_script.write_text(
        "\n".join(
            [
                json.dumps({"narrator": "Chapter 1\n\n"}),
                json.dumps(
                    {
                        "menolly": {
                            "song": {
                                "lyrics": song_lyrics,
                                "style": "folk harp ballad",
                                "song_id": sid,
                                "title": "Harpers Ballad",
                            }
                        }
                    }
                ),
                json.dumps({"narrator": "The fire-lizards settled along the rafters."}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    # Chapter 2 opens with a subtitled heading (NOT a bare duplicate!) -> must be preserved in full.
    ch2_script = project / "script" / "02-chapter_2.jsonl"
    ch2_script.write_text(
        "\n".join(
            [
                json.dumps({"narrator": "Chapter 2: The Crossing"}),
                json.dumps({"narrator": "Dawn broke over the bay."}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    announced_texts: list[str] = []

    def synth_tts(jobs: list[dict], _output_dir: Path) -> None:
        for job in jobs:
            out_path = Path(job["output_path"])
            if out_path.stem.endswith(".announce"):
                announced_texts.append(job["text"])
                dur = 1.0
                freq = 523.0
            else:
                # Heading line 0.8s, prose line 1.2s at canonical 24 kHz mono
                dur = 0.8 if job["text"].strip().startswith("Chapter") else 1.2
                freq = 440.0
            tt = np.arange(round(dur * sr), dtype=np.float32) / sr
            pcm = np.round(0.25 * np.sin(2.0 * np.pi * freq * tt) * 32767.0).astype("<i2")
            params = SimpleNamespace(nchannels=1, sampwidth=2, framerate=sr)
            audio_synth.write_line_wav(out_path, pcm.tobytes(), params, job)

    monkeypatch.setattr(tts_engine, "voices_ready", lambda _d: True)
    monkeypatch.setattr(tts_engine, "speaker_set", lambda _d: {"narrator", "menolly"})
    monkeypatch.setattr(tts_engine, "engine_name", lambda *_args: "test-tts")
    monkeypatch.setattr(tts_engine, "synthesize_jobs", synth_tts)

    # Synthesize both chapters via the real audio_synth pipeline.
    ch1_wav = audio_synth.synthesize_chapter(ch1_script, project / "audio", project / "voices", {"narrator", "menolly"})
    ch2_wav = audio_synth.synthesize_chapter(ch2_script, project / "audio", project / "voices", {"narrator", "menolly"})
    assert demucs_calls["count"] == 1

    # Verify song line inside chapter 1 was trimmed to <= ~10s instrumental + 8s vocals (~18s total, down from 44s).
    ch1_timeline = json.loads(ch1_wav.with_suffix(".timeline.json").read_text(encoding="utf-8"))
    song_entry = ch1_timeline["lines"][1]
    assert song_entry["speaker"] == "menolly (song)"
    song_dur = song_entry["end"] - song_entry["start"]
    assert 17.5 <= song_dur <= 19.0

    # Verify both vocal bands (660 Hz and 880 Hz) survive intact in the derived song wav.
    derived_dir = music_gen.derived_cache_dir(project)
    derived_wavs = list(derived_dir.glob("*.wav"))
    assert len(derived_wavs) == 1
    derived_samples, dsr = music_gen._read_mono_float(derived_wavs[0], target_rate=sr)
    freqs = np.fft.rfftfreq(len(derived_samples), d=1.0 / dsr)
    spectrum = np.abs(np.fft.rfft(derived_samples))
    band_660 = float(np.max(spectrum[(freqs >= 655) & (freqs <= 665)]))
    band_880 = float(np.max(spectrum[(freqs >= 875) & (freqs <= 885)]))
    assert band_660 > 1000.0 and band_880 > 1000.0

    ch1_bytes_before = ch1_wav.read_bytes()
    ch1_raw_dur = get_audio_duration(ch1_wav)
    ch2_raw_dur = get_audio_duration(ch2_wav)

    # Assemble M4B and verify full announcements + selective duplicate-opening suppression.
    m4b_path = assemble_m4b(project, "Synthetic Book", "Test Author")
    assert m4b_path.is_file()
    assert announced_texts == ["Synthetic Book. Chapter 1.", "Synthetic Book. Chapter 2."]
    # Canonical chapter WAV on disk was NEVER mutated.
    assert ch1_wav.read_bytes() == ch1_bytes_before

    # Verify chapter 1 dropped the 0.8s duplicate opening while chapter 2 kept its full duration.
    expectation = expectation_from_audio(
        project / "audio",
        title="Synthetic Book",
        author="Test Author",
        cover=cover_path,
    )
    chime_dur = get_audio_duration(project / "audio" / "chime.wav")
    pre_roll = chime_dur + m4b_assemble.PAUSE_AFTER_CHIME_SEC + 1.0 + m4b_assemble.PAUSE_AFTER_ANNOUNCEMENT_SEC
    ch1_expected_len = pre_roll + (ch1_raw_dur - 0.8)
    ch2_expected_len = pre_roll + ch2_raw_dur
    assert (expectation.chapters[0].end - expectation.chapters[0].start) == pytest.approx(ch1_expected_len, abs=0.05)
    assert (expectation.chapters[1].end - expectation.chapters[1].start) == pytest.approx(ch2_expected_len, abs=0.05)

    # Full audiobook_verify passes cleanly against the assembled M4B!
    # Re-mux cover copy isn't required when require_generated_cover=False, so test duration + chapters parity via manifest.
    manifest_path = write_manifest(project / "audiobook_verify.json", expectation, m4b=m4b_path)
    report = verify_audiobook(m4b_path, manifest_path, title="Synthetic Book", author="Test Author", cover=cover_path)
    for check_name in ("m4b_readable", "m4b_bytes_bound", "decode_clean", "duration_parity", "chapter_count_parity", "chapter_order_parity"):
        assert report.checks[check_name]["ok"], f"{check_name}: {report.checks[check_name]}"


def test_chapter_display_name_recovers_collapsed_part_slug_and_trims_both_openings(tmp_path):
    from src.m4b_assemble import chapter_display_name, duplicate_opening_trim_seconds

    chapters_dir = tmp_path / "chapters"
    audio_dir = tmp_path / "audio"
    chapters_dir.mkdir()
    audio_dir.mkdir()

    (chapters_dir / "01-part_iweyr_search.txt").write_text(
        "PART I Weyr Search\n\nLessa woke, cold.\n", encoding="utf-8",
    )
    (chapters_dir / "12-part_ivthe_cold_between.txt").write_text(
        "PART IV The Cold Between\n\nF'lar stared.\n", encoding="utf-8",
    )
    wav = audio_dir / "01-part_iweyr_search.wav"
    wav.write_bytes(b"RIFF")
    wav12 = audio_dir / "12-part_ivthe_cold_between.wav"
    wav12.write_bytes(b"RIFF")

    name1 = chapter_display_name(wav)
    name12 = chapter_display_name(wav12)
    assert name1 == "Part I Weyr Search"
    assert name12 == "Part IV The Cold Between"

    timeline = audio_dir / "01-part_iweyr_search.timeline.json"
    timeline.write_text(
        json.dumps(
            {
                "chapter": "01-part_iweyr_search",
                "lines": [
                    {"index": 0, "speaker": "narrator", "text": "Part Iweyr Search", "start": 0.0, "end": 1.75},
                    {"index": 1, "speaker": "narrator", "text": "PART I Weyr Search\n\n", "start": 1.75, "end": 3.5},
                    {"index": 2, "speaker": "narrator", "text": "Lessa woke, cold.", "start": 3.5, "end": 8.0},
                ],
            }
        ),
        encoding="utf-8",
    )
    assert duplicate_opening_trim_seconds(wav, name1, chapter_duration=8.0) == pytest.approx(3.5)
