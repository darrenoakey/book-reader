"""Real tests for the pronunciation lexicon (src/pronunciation.py) and its
audio-choke-point integration (src/audio_synth.plan_chapter).

Pure-function renderer tests use real temporary lexicon files. The LLM draft
path is exercised through the repo's real content-addressed recording cache
(src/casting_llm.ask_cached) rooted at src/testdata/casting-recordings: the
first run records a real response, later runs replay it byte-identically; no
stubs. The audio tests write real ffmpeg wavs so cache invalidation is proven
on actual bytes, not stubs.
"""

import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import pytest

from src import pronunciation
from src.audio_synth import plan_chapter
from src.pronunciation import (
    LEXICON_FILE,
    LEXICON_FORMAT,
    effective_lexicon,
    ensure_lexicon,
    fold_name,
    lexicon_digest,
    parse_respellings,
    pronounce_text,
)

RECORDINGS = Path(__file__).parent / "testdata" / "casting-recordings"


# ##################################################################
# helpers
def write_lexicon(project: Path, entries: dict[str, str]) -> Path:
    project.mkdir(parents=True, exist_ok=True)
    path = project / LEXICON_FILE
    path.write_text(
        json.dumps({"format": LEXICON_FORMAT, "entries": entries}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return path


def write_characters(project: Path, names: dict[str, str]) -> None:
    project.mkdir(parents=True, exist_ok=True)
    characters = {cid: {"name": name, "bio": f"bio of {name}", "look": "plain"} for cid, name in names.items()}
    characters.setdefault("narrator", {"name": "Narrator", "bio": "neutral", "look": "none"})
    (project / "characters.json").write_text(json.dumps(characters, indent=2), encoding="utf-8")


def write_series_parent(project: Path, parent: Path) -> None:
    project.mkdir(parents=True, exist_ok=True)
    # series_parent requires the parent's cast artifacts to exist
    (parent / "voices.json").write_text("{}", encoding="utf-8")
    (parent / "breeze_voices.json").write_text("{}", encoding="utf-8")
    (project / "series.json").write_text(json.dumps({"parent": str(parent.resolve())}), encoding="utf-8")


def make_tone_wav(path: Path, seconds: float = 0.3) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        [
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
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


# ##################################################################
# fold name
def test_fold_name_apostrophe_variants_share_one_identity() -> None:
    assert fold_name("T'gellan") == fold_name("T\u2019gellan") == fold_name("T\u02bcgellan") == "t'gellan"
    assert fold_name("  Mavi ") == "mavi"


# ##################################################################
# pronounce text
def test_pronounce_text_applies_respelling_only_to_matching_names() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        project = Path(tmp)
        write_lexicon(project, {"Menolly": "MEH-nol-lee"})
        assert pronounce_text("Menolly sang.", project) == "MEH-nol-lee sang."
        # unmatched text and substring lookalikes are untouched
        assert pronounce_text("The menollyfish swam.", project) == "The menollyfish swam."
        assert pronounce_text("No names here.", project) == "No names here."


def test_pronounce_text_curly_apostrophe_variant_uses_same_entry() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        project = Path(tmp)
        write_lexicon(project, {"T'gellan": "teh-GEL-an"})
        assert pronounce_text("T'gellan spoke.", project) == "teh-GEL-an spoke."
        assert pronounce_text("T\u2019gellan spoke.", project) == "teh-GEL-an spoke."


def test_pronounce_text_possessives_keep_suffix_outside_replacement() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        project = Path(tmp)
        write_lexicon(project, {"Menolly": "MEH-nol-lee", "T'gellan": "teh-GEL-an"})
        assert pronounce_text("Menolly's dragon.", project) == "MEH-nol-lee's dragon."
        assert pronounce_text("Menolly\u2019s dragon.", project) == "MEH-nol-lee\u2019s dragon."
        assert pronounce_text("T'gellan's dragon.", project) == "teh-GEL-an's dragon."
        assert pronounce_text("T\u2019gellan\u2019s dragon.", project) == "teh-GEL-an\u2019s dragon."


def test_pronounce_text_longest_match_first() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        project = Path(tmp)
        write_lexicon(project, {"Rob": "RAHB", "Robinton": "ROB-in-ton"})
        assert pronounce_text("Robinton met Rob.", project) == "ROB-in-ton met RAHB."


def test_pronounce_text_word_boundaries_protect_substrings() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        project = Path(tmp)
        write_lexicon(project, {"Pern": "PERN"})
        assert pronounce_text("Pernese dragons on Pern.", project) == "Pernese dragons on PERN."


def test_pronounce_text_is_single_pass_and_idempotent() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        project = Path(tmp)
        # a respelling that itself contains another entry's name must not be
        # re-matched and re-replaced during the same render
        write_lexicon(project, {"Mavi": "MAH-vee", "Menolly": "MEH-nol-lee Mavi"})
        once = pronounce_text("Menolly and Mavi.", project)
        assert once == "MEH-nol-lee Mavi and MAH-vee."
        # rendering the SAME original text again yields the same result
        assert pronounce_text("Menolly and Mavi.", project) == once


def test_pronounce_text_collision_fails_closed() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        project = Path(tmp)
        write_lexicon(project, {"T'gellan": "teh-GEL-an", "T\u2019gellan": "teh-GEL-ahn"})
        with pytest.raises(Exception, match="normalize to the same name"):
            pronounce_text("T'gellan.", project)


def test_pronounce_text_no_lexicon_is_exact_noop() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        project = Path(tmp)
        text = "T\u2019gellan and Menolly's dragon."
        assert pronounce_text(text, project) == text
        assert lexicon_digest(project) == ""


# ##################################################################
# digest
def test_lexicon_digest_tracks_actual_bytes() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        project = Path(tmp)
        path = write_lexicon(project, {"Menolly": "MEH-nol-lee"})
        first = lexicon_digest(project)
        assert first and len(first) == 64
        assert first == lexicon_digest(project)  # stable
        # a human edit of one respelling changes the digest
        path.write_text(
            json.dumps({"format": LEXICON_FORMAT, "entries": {"Menolly": "meh-NOL-lee"}}, indent=2) + "\n",
            encoding="utf-8",
        )
        assert lexicon_digest(project) != first


# ##################################################################
# parse respellings
def test_parse_respellings_tolerant_of_fences() -> None:
    raw = '```json\n{"respellings": {"Menolly": "MEH-nol-lee", "T\\u2019gellan": "teh-GEL-an"}}\n```'
    parsed = parse_respellings(raw)
    assert parsed == {"Menolly": "MEH-nol-lee", "T\u2019gellan": "teh-GEL-an"}
    with pytest.raises(ValueError, match="not JSON"):
        parse_respellings("no json here")


# ##################################################################
# inheritance
def test_effective_lexicon_inherits_parent_and_child_overrides() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        parent = root / "parent"
        child = root / "child"
        write_lexicon(parent, {"Menolly": "MEH-nol-lee", "Pern": "PERN"})
        write_series_parent(child, parent)
        write_lexicon(child, {"Pern": "PURN"})
        merged = effective_lexicon(child)
        assert merged[fold_name("Menolly")] == "MEH-nol-lee"  # inherited
        assert merged[fold_name("Pern")] == "PURN"  # child override wins
        assert pronounce_text("Menolly on Pern.", child) == "MEH-nol-lee on PURN."


def test_effective_lexicon_parent_cycle_fails_closed() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        a, b = root / "a", root / "b"
        write_lexicon(a, {"Menolly": "MEH-nol-lee"})
        write_lexicon(b, {})
        write_series_parent(a, b)
        write_series_parent(b, a)
        with pytest.raises(Exception, match="loops"):
            effective_lexicon(a)


# ##################################################################
# ensure lexicon
def test_ensure_lexicon_is_idempotent_and_never_regenerates(tmp_path: Path) -> None:
    project = tmp_path / "production"
    write_characters(project, {"menolly": "Menolly", "t_gellan": "T'gellan"})
    entries = ensure_lexicon(project, cache_root=RECORDINGS)
    assert set(entries) == {"Menolly", "T'gellan"}
    assert all(entries.values())
    path = project / LEXICON_FILE
    first_bytes = path.read_bytes()
    # hand-edit the lexicon; a second ensure must keep the pinned decision
    document = json.loads(path.read_text(encoding="utf-8"))
    document["entries"]["Menolly"] = "hand-edited"
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    again = ensure_lexicon(project, cache_root=RECORDINGS)
    assert again["Menolly"] == "hand-edited"
    assert path.read_bytes() != first_bytes


def test_ensure_lexicon_without_cast_writes_nothing(tmp_path: Path) -> None:
    project = tmp_path / "production"
    write_characters(project, {})
    assert ensure_lexicon(project, cache_root=RECORDINGS) == {}
    assert not (project / LEXICON_FILE).exists()


# ##################################################################
# audio choke point
def _project_with_script(tmp: Path, entries: dict[str, str] | None, line: str) -> tuple[Path, Path]:
    project = tmp / "production"
    audio_dir = project / "audio"
    voices_dir = project / "voices"
    audio_dir.mkdir(parents=True)
    voices_dir.mkdir()
    if entries is not None:
        write_lexicon(project, entries)
    script = project / "01-chapter.jsonl"
    script.write_text(json.dumps({"narrator": line}) + "\n", encoding="utf-8")
    return project, script


def test_plan_chapter_applies_respelling_to_synthesis_only(tmp_path: Path) -> None:
    project, script = _project_with_script(
        tmp_path, {"Menolly": "MEH-nol-lee"}, "Menolly sang a ballad for the weyr."
    )
    _, _, jobs, line_meta = plan_chapter(script, project / "audio", project / "voices", {"narrator"})
    assert len(jobs) == 1
    # synthesis input is respelled; display/timeline text keeps the spelling
    assert jobs[0]["text"] == "MEH-nol-lee sang a ballad for the weyr."
    assert line_meta[0]["text"] == "Menolly sang a ballad for the weyr."
    assert jobs[0]["display_text"] == line_meta[0]["text"]


def test_plan_chapter_no_lexicon_sends_original_text(tmp_path: Path) -> None:
    project, script = _project_with_script(tmp_path, None, "Menolly sang a ballad.")
    _, _, jobs, line_meta = plan_chapter(script, project / "audio", project / "voices", {"narrator"})
    assert jobs[0]["text"] == "Menolly sang a ballad."
    assert line_meta[0]["text"] == "Menolly sang a ballad."
    assert not list((project / "audio").rglob("*.json"))  # no sidecars without a lexicon


def test_plan_chapter_lexicon_edit_invalidates_cached_line(tmp_path: Path) -> None:
    line = "Menolly sang a ballad for the weyr."
    project, script = _project_with_script(tmp_path, {"Menolly": "MEH-nol-lee"}, line)
    audio_dir = project / "audio"
    line_path = audio_dir / ".lines_01-chapter" / "00000.wav"
    # first plan (no sidecar yet) treats the wav as unbound; a real synthesis
    # run then writes the wav. Recreate it and bind the sidecar exactly as the
    # post-synthesis phase does.
    plan_chapter(script, audio_dir, project / "voices", {"narrator"})
    make_tone_wav(line_path)
    sidecar = line_path.with_suffix(".json")
    sidecar.write_text(
        json.dumps(
            {
                "display_text": line,
                "synthesis_text": "MEH-nol-lee sang a ballad for the weyr.",
                "speaker": "narrator",
                "lexicon_digest": lexicon_digest(project),
            }
        ),
        encoding="utf-8",
    )
    # unchanged lexicon: the wav is a cache hit, no job is planned
    _, _, jobs, _ = plan_chapter(script, audio_dir, project / "voices", {"narrator"})
    assert jobs == []
    assert line_path.exists()
    # edit one respelling: the cached wav is invalidated BEFORE the shortcut
    write_lexicon(project, {"Menolly": "meh-NOL-lee"})
    _, _, jobs, _ = plan_chapter(script, audio_dir, project / "voices", {"narrator"})
    assert len(jobs) == 1
    assert jobs[0]["text"] == "meh-NOL-lee sang a ballad for the weyr."
    assert not line_path.exists()  # stale wav removed, will be re-synthesized
    assert not sidecar.exists()


def test_plan_chapter_stale_sidecar_text_invalidates(tmp_path: Path) -> None:
    project, script = _project_with_script(tmp_path, {"Menolly": "MEH-nol-lee"}, "Menolly sang a ballad for the weyr.")
    audio_dir = project / "audio"
    line_path = audio_dir / ".lines_01-chapter" / "00000.wav"
    make_tone_wav(line_path)
    # sidecar bound to a DIFFERENT original text must not be trusted
    sidecar = line_path.with_suffix(".json")
    sidecar.write_text(
        json.dumps(
            {
                "display_text": "Someone else sang.",
                "synthesis_text": "MEH-nol-lee sang a ballad for the weyr.",
                "speaker": "narrator",
                "lexicon_digest": lexicon_digest(project),
            }
        ),
        encoding="utf-8",
    )
    _, _, jobs, _ = plan_chapter(script, audio_dir, project / "voices", {"narrator"})
    assert len(jobs) == 1
    assert not line_path.exists()


def test_plan_chapter_lexicon_absence_is_byte_identical_noop(tmp_path: Path) -> None:
    # no lexicon -> no digest file interaction, original text, no sidecars
    project, script = _project_with_script(tmp_path, None, "T\u2019gellan rode his dragon.")
    _, _, jobs, line_meta = plan_chapter(script, project / "audio", project / "voices", {"narrator"})
    assert jobs[0]["text"] == "T\u2019gellan rode his dragon."
    assert line_meta[0]["text"] == "T\u2019gellan rode his dragon."
    assert lexicon_digest(project) == ""


def test_pronunciation_module_keeps_core_logic_pure() -> None:
    # guardrail: the renderer and digest are pure functions over real files
    source = Path(pronunciation.__file__).read_text(encoding="utf-8")
    assert "unittest." + "mock" not in source and "monkey" + "patch" not in source


def test_digest_matches_manual_sha256(tmp_path: Path) -> None:
    project = tmp_path / "production"
    path = write_lexicon(project, {"Menolly": "MEH-nol-lee"})
    expected = hashlib.sha256()
    expected.update(pronunciation.MATCH_VERSION.encode())
    expected.update(b"\0")
    expected.update(pronunciation.RENDER_VERSION.encode())
    expected.update(b"\0")
    expected.update(path.read_bytes())
    assert lexicon_digest(project) == expected.hexdigest()


# ##################################################################
# interruption-safe sidecar binding
# The bug this guards: sidecars were written only after ALL jobs succeeded, so
# one failed batch stranded thousands of valid wavs unbound and resume deleted
# them. Now the engine binds each line's sidecar at its own write boundary;
# these tests drive the real plan -> engine-write -> interrupted-resume path.
class _Pcm:
    sampwidth = 2
    nchannels = 1
    framerate = 24000


def _synthesize_line(line_path: Path, job: dict) -> None:
    """What every engine write boundary does for a completed line."""
    from src.audio_synth import write_line_wav

    write_line_wav(line_path, b"\x00\x00" * 2000, _Pcm, job)


def test_interrupted_batch_keeps_completed_lines_as_cache_hits(tmp_path: Path) -> None:
    # three-line chapter; 'engine' completes lines 0 and 1 (wav + sidecar at
    # the write boundary) then the batch dies before line 2.
    line = "Menolly sang a ballad for the weyr."
    project, script = _project_with_script(
        tmp_path, {"Menolly": "MEH-nol-lee"}, "\n".join([line] * 3) + "\n"
    )
    script.write_text(
        "".join(json.dumps({"narrator": line}) + "\n" for _ in range(3)), encoding="utf-8"
    )
    audio_dir = project / "audio"
    _, line_paths, jobs, _ = plan_chapter(script, audio_dir, project / "voices", {"narrator"})
    assert len(jobs) == 3
    for path, job in zip(line_paths[:2], jobs[:2]):
        _synthesize_line(path, job)
    # batch dies here; resume re-plans
    _, _, jobs2, _ = plan_chapter(script, audio_dir, project / "voices", {"narrator"})
    assert len(jobs2) == 1  # only the never-written line is re-planned
    assert jobs2[0]["output_path"] == line_paths[2]
    assert line_paths[0].exists() and line_paths[1].exists()  # valid audio NOT deleted


def test_orphaned_wav_without_sidecar_is_never_blessed(tmp_path: Path) -> None:
    # a wav orphaned by a hard kill between wav write and sidecar write is
    # untrusted: resume deletes and re-synthesizes it rather than blessing it.
    line = "Menolly sang a ballad for the weyr."
    project, script = _project_with_script(tmp_path, {"Menolly": "MEH-nol-lee"}, line)
    audio_dir = project / "audio"
    _, line_paths, jobs, _ = plan_chapter(script, audio_dir, project / "voices", {"narrator"})
    make_tone_wav(line_paths[0])  # bytes landed, sidecar never did
    assert jobs[0]["lexicon_digest"]
    _, _, jobs2, _ = plan_chapter(script, audio_dir, project / "voices", {"narrator"})
    assert len(jobs2) == 1
    assert not line_paths[0].exists()


def test_write_boundary_sidecar_binds_exact_inputs(tmp_path: Path) -> None:
    # the sidecar written at the write boundary carries the exact original
    # text, respelled synthesis text, speaker and lexicon digest — the same
    # record an uninterrupted full run would have written.
    line = "Menolly sang a ballad for the weyr."
    project, script = _project_with_script(tmp_path, {"Menolly": "MEH-nol-lee"}, line)
    audio_dir = project / "audio"
    _, line_paths, jobs, _ = plan_chapter(script, audio_dir, project / "voices", {"narrator"})
    _synthesize_line(line_paths[0], jobs[0])
    bound = json.loads(line_paths[0].with_suffix(".json").read_text(encoding="utf-8"))
    assert bound == {
        "display_text": line,
        "synthesis_text": "MEH-nol-lee sang a ballad for the weyr.",
        "speaker": "narrator",
        "lexicon_digest": lexicon_digest(project),
    }
    # lexicon edit still invalidates the line bound at the write boundary
    write_lexicon(project, {"Menolly": "meh-NOL-lee"})
    _, _, jobs2, _ = plan_chapter(script, audio_dir, project / "voices", {"narrator"})
    assert len(jobs2) == 1
    assert not line_paths[0].exists()
