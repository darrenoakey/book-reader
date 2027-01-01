"""Synthetic, offline coverage of the pronunciation-to-audio boundaries."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.audio_synth import (
    _plan_song_fallback,
    _publish_chapter,
    line_job_cached,
    plan_chapter,
    pronunciation_cache_current,
    split_long_text,
    write_line_wav,
    write_timeline,
)
from src.m4b_assemble import (
    PRONUNCIATION_M4B_RECEIPT,
    _announce_cache_valid,
    _announcement_plan,
    assemble_m4b,
)
from src.pronunciation import LEXICON_FILE, LEXICON_FORMAT, resolve_pronunciation

_PCM = SimpleNamespace(sampwidth=2, nchannels=1, framerate=24000)


def _wav(path: Path, frames: int = 2400, job: dict | None = None) -> None:
    write_line_wav(path, b"\0\0" * frames, _PCM, job)


def _lexicon(project: Path, entries: dict[str, str]) -> None:
    (project / LEXICON_FILE).write_text(json.dumps({"format": LEXICON_FORMAT, "entries": entries}))


def _script(project: Path, value: str | dict) -> Path:
    path = project / "script" / "01-chapter.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"narrator": value}) + "\n")
    return path


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_split_protects_original_mark_and_whitespace_and_refreshes_only_affected_v3(tmp_path: Path) -> None:
    text = ("The words " * 17) + "Dr.\tＱevri\u0301n speaks. " + ("Listen now. " * 20).rstrip()
    script = _script(tmp_path, text)
    original = script.read_bytes()
    audio = tmp_path / "audio"
    chapter = audio / "01-chapter.wav"
    _lexicon(tmp_path, {"Dr. Qevrín": "Doctor KEV-rin"})
    pronunciation = resolve_pronunciation(tmp_path)
    _wav(chapter)
    legacy = split_long_text(text)
    assert legacy[0].endswith("Dr.") and legacy[1].startswith("Ｑevri\u0301n")
    write_timeline(chapter, [], pronunciation.digest)
    assert not pronunciation_cache_current(tmp_path)

    _, paths, jobs, meta = plan_chapter(script, audio, tmp_path / "voices", {"narrator"})
    assert len(jobs) > 1
    assert sum(job["text"].count("Doctor kev-rin") for job in jobs) == 1
    assert "Dr.\tＱevri\u0301n" in meta[0]["text"]
    assert " ".join(item["text"] for item in meta) == text
    for job in jobs:
        _wav(job["output_path"], job=job)
    _publish_chapter(chapter, paths, meta, pronunciation.digest)
    assert pronunciation_cache_current(tmp_path)
    assert script.read_bytes() == original
    timeline = json.loads(chapter.with_suffix(".timeline.json").read_text())
    assert [line["text"] for line in timeline["lines"]] == [item["text"] for item in meta]

    # A v3 cache made with a different entry that does not cross a split is
    # still current, with its exact existing receipt and WAV bytes untouched.
    _lexicon(tmp_path, {"Listen": "LISS-en"})
    write_timeline(chapter, [], resolve_pronunciation(tmp_path).digest)
    before = _sha(chapter.with_suffix(".timeline.json")), _sha(chapter)
    assert pronunciation_cache_current(tmp_path)
    assert (_sha(chapter.with_suffix(".timeline.json")), _sha(chapter)) == before


@pytest.mark.parametrize("with_lexicon", [False, True])
def test_song_fallback_uses_scoped_line_and_chapter_bindings(tmp_path: Path, with_lexicon: bool) -> None:
    lyrics = "Dr.\nQevrin sings."
    sid = "synthetic-song"
    script = _script(tmp_path, {"song": {"lyrics": lyrics, "title": "Sung song", "song_id": sid}})
    script_bytes = script.read_bytes()
    if with_lexicon:
        _lexicon(tmp_path, {"Dr. Qevrin": "Doctor KEV-rin"})
    pronunciation = resolve_pronunciation(tmp_path)
    audio = tmp_path / "audio"
    chapter = audio / "01-chapter.wav"
    line_dir = audio / ".lines_01-chapter"
    cached_wav = line_dir / "00000.wav"
    _wav(chapter)
    _wav(cached_wav)
    legacy_line = {"index": 0, "speaker": "narrator", "text": lyrics.replace("\n", " "), "path": cached_wav}
    write_timeline(chapter, [legacy_line], pronunciation.digest or None)
    assert not pronunciation_cache_current(tmp_path)
    # A successfully sung chapter remains usable with its old receipt.
    sung_line = {**legacy_line, "speaker": "narrator (song)", "text": "[song: Sung song]"}
    write_timeline(chapter, [sung_line], pronunciation.digest or None)
    assert pronunciation_cache_current(tmp_path)

    def plan() -> tuple[list[Path], list[dict], list[dict]]:
        paths: list[Path] = []
        meta: list[dict] = []
        jobs: list[dict] = []
        _plan_song_fallback(lyrics, sid, "narrator", line_dir, paths, meta, jobs, 0, resolve_pronunciation(tmp_path))
        return paths, meta, jobs

    paths, meta, jobs = plan()
    assert paths == [cached_wav]
    assert [job["text"] for job in jobs] == ["Doctor kev-rin sings." if with_lexicon else lyrics]
    assert meta[0]["text"] == jobs[0]["display_text"] == lyrics
    # Regeneration must not modify a sung original even if the line WAV was
    # previously a hard link to a canonical music asset.
    sung_original = tmp_path / "sung.wav"
    sung_original.hardlink_to(cached_wav)
    original = sung_original.read_bytes()
    _wav(cached_wav, 4800, job=jobs[0])
    assert sung_original.read_bytes() == original
    assert plan()[2] == []
    _publish_chapter(chapter, paths, meta, pronunciation.digest)
    assert pronunciation_cache_current(tmp_path)
    assert script.read_bytes() == script_bytes
    assert json.loads(chapter.with_suffix(".timeline.json").read_text())["lines"][0]["text"] == lyrics
    assert not line_job_cached({**jobs[0], "narrated_song_id": "other-song"})
    assert not line_job_cached({**jobs[0], "speaker": "other-speaker"})
    if with_lexicon:
        _lexicon(tmp_path, {"Dr. Qevrin": "Doctor KEH-vrin"})
        assert not pronunciation_cache_current(tmp_path)
        assert plan()[2][0]["text"] == "Doctor keh-vrin sings."
    # Matching metadata cannot bless independently replaced WAV bytes.
    replacement = tmp_path / "replacement.wav"
    _wav(replacement, 7200)
    replacement.replace(cached_wav)
    assert not line_job_cached(jobs[0])


def test_respelling_invalidates_legacy_m4b_and_never_consumes_unbound_announcement(tmp_path: Path) -> None:
    script = _script(tmp_path, "The chapter body.")
    audio = tmp_path / "audio"
    chapter = audio / f"{script.stem}.wav"
    announce = chapter.with_suffix(".announce.wav")
    _lexicon(tmp_path, {"Qevrin": "KEV-rin"})
    pronunciation = resolve_pronunciation(tmp_path)
    _wav(chapter)
    write_timeline(chapter, [], pronunciation.digest)
    _wav(audio / "chime.wav")
    _wav(announce, 12000)
    raw = {"version": 1, "speaker": "narrator", "text": "Qevrin. Chapter."}
    sidecar = announce.with_suffix(".json")
    sidecar.write_text(json.dumps(raw))
    expected = _announcement_plan("Qevrin", [chapter], pronunciation)[announce]
    assert expected["text"] == raw["text"]
    assert expected["synthesis_text"] == "kev-rin. Chapter."
    assert not _announce_cache_valid(announce, expected)

    # Seed the real legacy receipt shape and a cached export. An old receipt
    # with the very same lexicon digest must not bless raw announcement audio.
    m4b = assemble_m4b(tmp_path, "Qevrin", "Author")
    receipt_path = tmp_path / PRONUNCIATION_M4B_RECEIPT
    current = json.loads(receipt_path.read_text())
    assert current["announcements"] == [[announce.name, expected, None]]
    legacy = {key: value for key, value in current.items() if key != "announcements"}
    receipt_path.write_text(json.dumps(legacy))
    source_hashes = _sha(chapter), _sha(announce)
    assert assemble_m4b(tmp_path, "Qevrin", "Author") == m4b
    assert json.loads(receipt_path.read_text()) == current
    assert (_sha(chapter), _sha(announce)) == source_hashes

    # A matching local announcement can be used even with no TTS service;
    # the assembled export binds the actual rendered WAV bytes.
    sidecar.write_text(json.dumps({**expected, "wav_sha256": _sha(announce)}))
    before = _sha(m4b)
    assert assemble_m4b(tmp_path, "Qevrin", "Author") == m4b
    assert _sha(m4b) != before
    assert json.loads(receipt_path.read_text())["announcements"] == [[announce.name, expected, _sha(announce)]]
    mtime = m4b.stat().st_mtime_ns
    assert assemble_m4b(tmp_path, "Qevrin", "Author") == m4b
    assert m4b.stat().st_mtime_ns == mtime

    # Removing a pronunciation cannot reuse its old respelled announcement.
    (tmp_path / LEXICON_FILE).unlink()
    write_timeline(chapter, [], "")
    assert assemble_m4b(tmp_path, "Qevrin", "Author") == m4b
    assert json.loads(receipt_path.read_text())["announcements"] == [[announce.name, raw, None]]
    assert (_sha(chapter), _sha(announce)) == source_hashes


def test_unaffected_authored_m4b_keeps_existing_cache(tmp_path: Path) -> None:
    script = _script(tmp_path, "Body text.")
    audio = tmp_path / "audio"
    chapter = audio / f"{script.stem}.wav"
    announce = chapter.with_suffix(".announce.wav")
    _lexicon(tmp_path, {"Qevrin": "KEV-rin"})
    pronunciation = resolve_pronunciation(tmp_path)
    _wav(chapter)
    _wav(announce)
    write_timeline(chapter, [], pronunciation.digest)
    marker = tmp_path / "authored.wav"
    _wav(marker)
    asset = {"path": marker.name, "sha256": _sha(marker)}
    (tmp_path / "music_assets.json").write_text(json.dumps({"version": 1, "intro_bed": asset, "chapter_marker": asset}))
    # A preexisting unbound raw announcement is allowed for authored books
    # when neither the heading nor book title contains a matching spelling.
    m4b = assemble_m4b(tmp_path, "No matching names", "Author")
    receipt = tmp_path / PRONUNCIATION_M4B_RECEIPT
    assert "announcements" not in json.loads(receipt.read_text())
    cache = tmp_path / "authored_m4b_cache.json"
    assert cache.is_file()
    paths = (m4b, receipt, cache, marker, announce, chapter)
    before = [(_sha(path), path.stat().st_mtime_ns) for path in paths]
    assert assemble_m4b(tmp_path, "No matching names", "Author") == m4b
    assert [(_sha(path), path.stat().st_mtime_ns) for path in paths] == before

def test_unchanged_announcement_receipt_keeps_verified_wave_across_digest(tmp_path: Path) -> None:
    from src.m4b_assemble import _announce_cache_valid, _announce_identity
    announce = tmp_path / "01-chapter.announce.wav"
    _wav(announce)
    _lexicon(tmp_path, {"Lambda": "Lam-da", "Jaxom": "JAX-om"})
    current = resolve_pronunciation(tmp_path)
    unchanged = _announce_identity("Lambda. Chapter.", current)
    changed = _announce_identity("Jaxom. Chapter.", current)
    sidecar = announce.with_suffix(".json")
    sidecar.write_text(json.dumps({**unchanged, "lexicon_digest": "a"*64, "wav_sha256": _sha(announce)}))
    assert _announce_cache_valid(announce, unchanged)
    sidecar.write_text(json.dumps({**changed, "synthesis_text": "JAX-om. Chapter.",
                                  "lexicon_digest": "a"*64, "wav_sha256": _sha(announce)}))
    assert not _announce_cache_valid(announce, changed)
