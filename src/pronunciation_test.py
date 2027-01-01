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
from src.data_recovery import OperationalError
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
        assert pronounce_text("Menolly sang.", project) == "meh-nol-lee sang."
        # unmatched text and substring lookalikes are untouched
        assert pronounce_text("The menollyfish swam.", project) == "The menollyfish swam."
        assert pronounce_text("No names here.", project) == "No names here."


def test_pronounce_text_curly_apostrophe_variant_uses_same_entry() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        project = Path(tmp)
        write_lexicon(project, {"T'gellan": "teh-GEL-an"})
        assert pronounce_text("T'gellan spoke.", project) == "teh-gel-an spoke."
        assert pronounce_text("T\u2019gellan spoke.", project) == "teh-gel-an spoke."


def test_pronounce_text_possessives_keep_suffix_outside_replacement() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        project = Path(tmp)
        write_lexicon(project, {"Menolly": "MEH-nol-lee", "T'gellan": "teh-GEL-an"})
        assert pronounce_text("Menolly's dragon.", project) == "meh-nol-lee's dragon."
        assert pronounce_text("Menolly\u2019s dragon.", project) == "meh-nol-lee\u2019s dragon."
        assert pronounce_text("T'gellan's dragon.", project) == "teh-gel-an's dragon."
        assert pronounce_text("T\u2019gellan\u2019s dragon.", project) == "teh-gel-an\u2019s dragon."


@pytest.mark.parametrize(
    ("entries", "source", "expected"),
    [
        ({"Straße": "ROAD", "Qov'rin": "KOV"}, "‹Straße; ＱＯＶ’ＲＩＮʼS!›", "‹road; kovʼS!›"),
        ({"Vela": "SHORT", "Vela Nova": "LONG"}, "Vela\u00a0 \tNova\n—  untouched", "long\n—  untouched"),
        ({"Café": "CA-FAY", "각": "GAK", "Ffion": "FEE"}, "Cafe\u0301/각/ﬀion", "ca-fay/gak/fee"),
        ({"1": "ONE", "2": "TWO", "Vela": "NAME", "Vela .": "BAD"}, "½ Vela …", "½ name …"),
        ({"Ari": "BASE", "Ari's": "EXACT", "Ari!": "BANG", "[Ari]": "TAG"},
         "ARI’S, ARI！ [ARI] Ariʼsibling", "exact, bang tag baseʼsibling"),
        ({"Ari's": "EXACT", "Ari": "BASE"}, "ＡＲＩ｀Ｓ and Ari", "exact and base"),
        ({"Ari": "BASE"}, "‹ＡＲＩ＇Ｓ›", "‹base＇Ｓ›"),
        ({"Μαΐα": "MY-A"}, "‹ΜΑΪ\u0301Α / μαϊ\u0301α!›", "‹my-a / my-a!›"),
        ({"Ari": "NAME"}, "¯Ari ¨Ari a\u0308Ari", "¯name ¨name a\u0308Ari"),
        ({"Ari": "NAME", "Ari!": "BANG", "[Ari]": "TAG"}, "Ari!Bex x[Ari]y xAri!", "bangBex xtagy xAri!"),
        ({"I": "EYE", "Ari": "NAME"}, "ı I i İ İAri a\u0338Ari Ari", "ı eye eye İ i\u0307ari a\u0338Ari name"),
    ],
)
def test_unicode_matching_uses_exact_source_spans(tmp_path: Path, entries: dict[str, str], source: str, expected: str) -> None:
    write_lexicon(tmp_path, entries)
    assert pronounce_text(source, tmp_path) == expected


def test_pronounce_text_longest_match_first() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        project = Path(tmp)
        write_lexicon(project, {"Rob": "RAHB", "Robinton": "ROB-in-ton"})
        assert pronounce_text("Robinton met Rob.", project) == "robinton met rahb."


def test_pronounce_text_word_boundaries_protect_substrings() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        project = Path(tmp)
        write_lexicon(project, {"Pern": "PERN"})
        assert pronounce_text("Pernese dragons on Pern.", project) == "Pernese dragons on pern."


def test_pronounce_text_is_single_pass_and_idempotent() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        project = Path(tmp)
        # a respelling that itself contains another entry's name must not be
        # re-matched and re-replaced during the same render
        write_lexicon(project, {"Mavi": "MAH-vee", "Menolly": "MEH-nol-lee Mavi"})
        once = pronounce_text("Menolly and Mavi.", project)
        assert once == "meh-nol-lee Mavi and mah-vee."
        # rendering the SAME original text again yields the same result
        assert pronounce_text("Menolly and Mavi.", project) == once


def test_pronounce_text_collision_fails_closed() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        project = Path(tmp)
        write_lexicon(project, {"T'gellan": "teh-GEL-an", "T\u2019gellan": "teh-GEL-ahn"})
        with pytest.raises(Exception, match="normalize to the same name"):
            pronounce_text("T'gellan.", project)


def test_approved_lexicon_rejects_literal_duplicate_json_keys(tmp_path: Path) -> None:
    path = tmp_path / LEXICON_FILE
    raw = b'{"format":"pronunciation-lexicon-v1","entries":{"Vela":"FIRST","Vela":"SECOND"}}'
    path.write_bytes(raw)
    with pytest.raises(OperationalError, match="duplicate JSON key 'Vela'"):
        pronounce_text("Vela", tmp_path)
    assert path.read_bytes() == raw


def test_approved_lexicon_rejects_canonically_equivalent_caseless_keys(tmp_path: Path) -> None:
    write_lexicon(tmp_path, {"Μαΐα": "FIRST", "ΜΑΪ\u0301Α": "SECOND"})
    with pytest.raises(OperationalError, match="normalize to the same name"):
        pronounce_text("Μαΐα", tmp_path)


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
@pytest.mark.parametrize(
    "raw",
    [
        '{"respellings":{"Nebor":"FIRST","NEBOR":"SECOND"}}',
        '{"Nebor":"FIRST"," Nebor ":"SECOND"}',
        '{"respellings":{"Nebor":"FIRST","Nebor":"SECOND"}}',
        '{"respellings":{"Nebo’r":"FIRST","Ｎｅｂｏʼｒ":"FIRST"}}',
        '{"respellings":{"Μαΐα":"FIRST","ΜΑΪ\u0301Α":"SECOND"}}',
    ],
)
def test_proposal_rejects_colliding_keys(raw: str) -> None:
    with pytest.raises(OperationalError, match="normalize to the same name"):
        parse_respellings(raw)


def test_uninherited_cast_collision_fails_before_drafting(tmp_path: Path) -> None:
    write_characters(tmp_path, {"one": "Nebor", "two": "ＮＥＢＯＲ"})
    with pytest.raises(OperationalError, match="normalize to the same name"):
        ensure_lexicon(tmp_path)
    assert not (tmp_path / LEXICON_FILE).exists()


@pytest.mark.parametrize("name", [" Vela ", "ＶＥＬＡ"])
def test_inheritance_cannot_hide_distinct_cast_owners(tmp_path: Path, name: str) -> None:
    parent, child = tmp_path / "parent", tmp_path / "child"
    path = write_lexicon(parent, {"Vela": "VEE-la"})
    before = path.read_bytes()
    write_series_parent(child, parent)
    write_characters(child, {"one": "Vela", "two": name})
    for operation in (ensure_lexicon, effective_lexicon):
        with pytest.raises(OperationalError, match="cast IDs 'one' and 'two'"):
            operation(child)
    assert not (child / LEXICON_FILE).exists()
    assert path.read_bytes() == before


@pytest.mark.parametrize("explicit", [None, "keh-VRIN"])
def test_explicit_same_spoken_variant_links_both_cast_owners(tmp_path: Path, explicit: str | None) -> None:
    parent, child = tmp_path / "parent", tmp_path / "child"
    source = write_lexicon(parent, {"Qevrin": "KEV-rin"})
    write_characters(parent, {"ancestor-id": "Qevrin"})
    write_series_parent(child, parent)
    cast = child / "characters.json"
    cast.write_text(json.dumps({"local-id": {"name": "Qev-rin", "aliases": ["Qev", "Harbor Master"]}}))
    entries = {"Qev-rin": explicit} if explicit else {}
    path = write_lexicon(child, entries)
    previous = lexicon_digest(child)
    document = json.loads(path.read_bytes())
    document["verified_same_spoken"] = {
        "Qev-rin": {
            "owner": "local-id", "ancestor_project": "../parent", "ancestor_owner": "ancestor-id", "canonical": "Qevrin",
        },
    }
    path.write_text(json.dumps(document))
    before = (source.read_bytes(), path.read_bytes(), cast.read_bytes())
    expected = "keh-vrin" if explicit else "kev-rin"
    assert ensure_lexicon(child) == entries
    assert pronunciation._draft_names(child) == []
    assert pronounce_text("Qev-rin / Qevrin / Qev / Harbor Master", child) == f"{expected} / kev-rin / Qev / Harbor Master"
    assert lexicon_digest(child) != previous
    assert (source.read_bytes(), path.read_bytes(), cast.read_bytes()) == before

    descendant = tmp_path / "descendant"
    write_series_parent(descendant, child)
    write_characters(descendant, {"local-id": "Qev-rin"})
    assert pronounce_text("Qev-rin", descendant) == ("keh-vrin" if explicit else "Qev-rin")

    # A same-looking cast ID is not sufficient: changing the verified owner's
    # name makes the declaration invalid instead of inventing a new mapping.
    write_characters(parent, {"ancestor-id": "Other", "new-id": "Qevrin"})
    with pytest.raises(OperationalError, match="must bind both cast display names"):
        effective_lexicon(child)


def test_metadata_aliases_are_not_implicitly_lexicon_entries(tmp_path: Path) -> None:
    parent, child = tmp_path / "parent", tmp_path / "child"
    lexicon = write_lexicon(parent, {"Qov'rin": "KOV", "Qovie": "KO-VEE"})
    write_series_parent(child, parent)
    cast = child / "characters.json"
    cast.write_text(json.dumps({"qov": {"name": "ＱＯＶ’ＲＩＮ", "aliases": ["Qovie", "Q"]}}), encoding="utf-8")
    inputs = [lexicon, cast, child / "series.json"]
    before = [path.read_bytes() for path in inputs]
    assert ensure_lexicon(child) == {}
    assert pronounce_text("ＱＯＶ’ＲＩＮ Qovie Q", child) == "kov ko-vee Q"
    assert not (child / LEXICON_FILE).exists()
    assert [path.read_bytes() for path in inputs] == before


def test_effective_lexicon_inherits_parent_and_child_overrides() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        parent = root / "parent"
        child = root / "child"
        write_lexicon(parent, {"Menolly": "MEH-nol-lee", "Pern": "PERN"})
        write_series_parent(child, parent)
        write_lexicon(child, {"Pern": "PURN"})
        merged = effective_lexicon(child)
        assert merged[fold_name("Menolly")] == "meh-nol-lee"  # inherited
        assert merged[fold_name("Pern")] == "purn"  # child override wins
        assert pronounce_text("Menolly on Pern.", child) == "meh-nol-lee on purn."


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
# ##################################################################
# pinned lexicon recording
# The idempotence test proves first-write and zero regenerations, not model
# quality (live drafting stays covered by the uncached ensure_lexicon tests
# above). Its provider answer is therefore a pinned, non-private synthetic
# recording in an exact-keyed cache fixture, seeded under the running
# router identity so no GPU call is ever made on any machine.
def _pinned_lexicon_cache(tmp_path: Path) -> Path:
    from src.casting_llm import ENTRY_VERSION, _key, router_identity
    from src.pronunciation import build_prompt

    names = ["Menolly", "T'gellan"]
    response = json.dumps(
        {"respellings": {"Menolly": "MEH-nol-lee", "T'gellan": "teh-GEL-an"}}
    )
    cache = tmp_path / "pinned-recordings"
    cache.mkdir()
    key = _key(build_prompt(names), 0.2, 4096)
    (cache / f"{key}.json").write_text(
        json.dumps(
            {
                "version": ENTRY_VERSION,
                "fixture": "pinned-synthetic",
                "router": router_identity(),
                "routes_used": ["pinned-synthetic-fixture"],
                "request": {"prompt": build_prompt(names), "temperature": 0.2, "max_tokens": 4096},
                "response": response,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return cache


def test_ensure_lexicon_is_idempotent_and_never_regenerates(tmp_path: Path) -> None:
    project = tmp_path / "production"
    write_characters(project, {"menolly": "Menolly", "t_gellan": "T'gellan"})
    recordings = _pinned_lexicon_cache(tmp_path)
    entries = ensure_lexicon(project, cache_root=recordings)
    assert entries == {"Menolly": "MEH-nol-lee", "T'gellan": "teh-GEL-an"}
    assert set(entries) == {"Menolly", "T'gellan"}
    assert all(entries.values())
    path = project / LEXICON_FILE
    first_bytes = path.read_bytes()
    # hand-edit the lexicon; a second ensure must keep the pinned decision
    document = json.loads(path.read_text(encoding="utf-8"))
    document["entries"]["Menolly"] = "hand-edited"
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    again = ensure_lexicon(project, cache_root=recordings)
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
    assert jobs[0]["text"] == "meh-nol-lee sang a ballad for the weyr."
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
                "synthesis_text": "meh-nol-lee sang a ballad for the weyr.",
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
    stale_wav, stale_binding = line_path.read_bytes(), sidecar.read_bytes()
    # edit one respelling: the cached wav is invalidated BEFORE the shortcut
    write_lexicon(project, {"Menolly": "meh-NOH-lee"})
    _, _, jobs, _ = plan_chapter(script, audio_dir, project / "voices", {"narrator"})
    assert len(jobs) == 1
    assert jobs[0]["text"] == "meh-noh-lee sang a ballad for the weyr."
    assert jobs[0]["output_path"] == line_path  # stale WAV is scheduled, not deleted
    assert line_path.read_bytes() == stale_wav
    assert sidecar.read_bytes() == stale_binding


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
                "synthesis_text": "meh-nol-lee sang a ballad for the weyr.",
                "speaker": "narrator",
                "lexicon_digest": lexicon_digest(project),
            }
        ),
        encoding="utf-8",
    )
    stale_wav, stale_binding = line_path.read_bytes(), sidecar.read_bytes()
    _, _, jobs, _ = plan_chapter(script, audio_dir, project / "voices", {"narrator"})
    assert len(jobs) == 1 and jobs[0]["output_path"] == line_path
    assert line_path.read_bytes() == stale_wav
    assert sidecar.read_bytes() == stale_binding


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


def test_unicode_audio_plan_keeps_canonical_bytes_and_expires_v2_digest(tmp_path: Path) -> None:
    line = "Straße; ＱＯＶ’ＲＩＮ’S,  unchanged."
    project, script = _project_with_script(tmp_path, {"Straße": "ROAD", "Qov'rin": "KOV"}, line)
    script.write_text(json.dumps({"narrator": line}, ensure_ascii=False) + "\n", encoding="utf-8")
    script_bytes = script.read_bytes()
    raw = (project / LEXICON_FILE).read_bytes()
    previous_digest = hashlib.sha256(b"pronounce-match-v2\0pronounce-render-v2\0" + raw).hexdigest()
    audio, voices = project / "audio", project / "voices"
    _, paths, jobs, _ = plan_chapter(script, audio, voices, {"narrator"})
    _synthesize_line(paths[0], {**jobs[0], "text": line, "lexicon_digest": previous_digest})
    old_receipt = paths[0].with_suffix(".json").read_bytes()
    _, _, jobs, line_meta = plan_chapter(script, audio, voices, {"narrator"})
    assert jobs[0]["text"] == "road; kov’S,  unchanged."
    assert jobs[0]["display_text"] == line_meta[0]["text"] == line
    assert jobs[0]["lexicon_digest"] == lexicon_digest(project) != previous_digest
    assert paths[0].with_suffix(".json").read_bytes() == old_receipt
    assert script.read_bytes() == script_bytes
    assert (project / LEXICON_FILE).read_bytes() == raw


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
    # untrusted: resume schedules replacement without deleting or blessing it.
    line = "Menolly sang a ballad for the weyr."
    project, script = _project_with_script(tmp_path, {"Menolly": "MEH-nol-lee"}, line)
    audio_dir = project / "audio"
    _, line_paths, jobs, _ = plan_chapter(script, audio_dir, project / "voices", {"narrator"})
    make_tone_wav(line_paths[0])  # bytes landed, sidecar never did
    assert jobs[0]["lexicon_digest"]
    _, _, jobs2, _ = plan_chapter(script, audio_dir, project / "voices", {"narrator"})
    assert len(jobs2) == 1
    assert jobs2[0]["output_path"] == line_paths[0]
    assert line_paths[0].is_file()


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
        "synthesis_text": "meh-nol-lee sang a ballad for the weyr.",
        "speaker": "narrator",
        "lexicon_digest": lexicon_digest(project),
    }
    # lexicon edit still invalidates the line bound at the write boundary
    write_lexicon(project, {"Menolly": "meh-NOH-lee"})
    _, _, jobs2, _ = plan_chapter(script, audio_dir, project / "voices", {"narrator"})
    assert len(jobs2) == 1
    assert jobs2[0]["output_path"] == line_paths[0]
    assert line_paths[0].is_file()


@pytest.mark.parametrize("local", [None, {"Velari": "veh-LAR-ee"}])
def test_inherited_digest_changes_when_grandparent_is_edited(tmp_path: Path, local: dict | None) -> None:
    ancestor, parent, child = (tmp_path / label for label in ("ancestor", "parent", "child"))
    write_lexicon(ancestor, {"Velari": "veh-LAIR-ee", "Qevrin": "KEV-rin"})
    write_lexicon(parent, {"VELARI": "veh-LAH-ree"})
    write_series_parent(parent, ancestor)
    write_series_parent(child, parent)
    if local is not None:
        write_lexicon(child, local)
    before = lexicon_digest(child)
    assert before and before == lexicon_digest(child)
    assert effective_lexicon(child) == {
        "velari": "veh-lah-ree" if local is None else "veh-lar-ee",
        "qevrin": "kev-rin",
    }
    write_lexicon(ancestor, {"Velari": "veh-LAIR-ee", "Qevrin": "KEH-vrin"})
    assert lexicon_digest(child) != before
    assert pronounce_text("Qevrin waits.", child) == "keh-vrin waits."


def test_normal_audio_step_reuses_then_rebuilds_parent_bound_chapter() -> None:
    from src import tts_engine
    from src.audio_synth import (
        pronunciation_cache_current,
        wav_duration,
        write_line_wav,
    )
    from src.step_runner import run_step

    root = Path(__file__).resolve().parent.parent / "output"
    root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="pronunciation-regression-", dir=root) as temporary:
        project = Path(temporary)
        parent = project / "parent"
        # run_step resolves the project from the synthetic source stem.
        source = project.with_suffix(".txt")
        parent.mkdir()
        write_series_parent(project, parent)
        write_lexicon(parent, {"Qev’rin": "KEV-rin"})
        write_characters(project, {"qevrin": "ＱＥＶ'ＲＩＮ"})
        (project / "voices").mkdir()
        manifest = "voices.json" if tts_engine.engine_name() == "qwen" else f"{tts_engine.engine_name()}_voices.json"
        (project / manifest).write_text('{"narrator": {}}', encoding="utf-8")
        (project / "script").mkdir()
        script = project / "script" / "01-chapter.jsonl"
        author_text = "Qev’rin waits."
        source_line = json.dumps({"narrator": author_text}) + "\n"
        script.write_text(source_line, encoding="utf-8")
        audio = project / "audio"
        chapter, _, jobs, _ = plan_chapter(script, audio, project / "voices", {"narrator"})
        assert jobs[0]["text"] == "kev-rin waits." and jobs[0]["lexicon_digest"]
        line = jobs[0]["output_path"]
        write_line_wav(line, b"\0\0" * 2400, _Pcm, jobs[0])
        assert not pronunciation_cache_current(project)
        assert run_step("audio", source) == 0
        assert pronunciation_cache_current(project)
        timeline = chapter.with_suffix(".timeline.json")
        assert json.loads(timeline.read_text())["lines"][0]["text"] == author_text
        assert not (project / LEXICON_FILE).exists()
        assert not plan_chapter(script, audio, project / "voices", {"narrator"})[2]
        assert wav_duration(chapter) == 0.1
        first = chapter.stat().st_mtime_ns
        assert run_step("audio", source) == 0
        assert chapter.stat().st_mtime_ns == first

        old_wav = line.read_bytes()
        old_sidecar = line.with_suffix(".json").read_bytes()
        parent_lexicon = write_lexicon(parent, {"Qev’rin": "keh-VRIN"})
        assert not pronunciation_cache_current(project)
        _, _, new_jobs, _ = plan_chapter(script, audio, project / "voices", {"narrator"})
        assert new_jobs[0]["text"] == "keh-vrin waits."
        assert new_jobs[0]["lexicon_digest"] != jobs[0]["lexicon_digest"]
        assert line.read_bytes() == old_wav
        assert line.with_suffix(".json").read_bytes() == old_sidecar
        assert wav_duration(chapter) == 0.1
        # Use the actual write boundary with synthetic PCM, then rerun the
        # normal step. No LLM or live TTS is needed to verify cache reuse.
        write_line_wav(line, b"\0\0" * 4800, _Pcm, new_jobs[0])
        assert run_step("audio", source) == 0
        assert pronunciation_cache_current(project)
        assert wav_duration(chapter) == 0.2
        assert json.loads(timeline.read_text())["lines"][0]["text"] == author_text
        assert script.read_text() == source_line
        assert not (project / LEXICON_FILE).exists()

        from src.data_recovery import OperationalError

        chapter_bytes, timeline_bytes = chapter.read_bytes(), timeline.read_bytes()
        parent_lexicon.write_text("not a lexicon", encoding="utf-8")
        with pytest.raises(OperationalError, match="lexicon is unreadable"):
            run_step("audio", source)
        assert chapter.read_bytes() == chapter_bytes
        assert timeline.read_bytes() == timeline_bytes


def test_only_uninherited_names_are_proposed_and_existing_overrides_stay_pinned(tmp_path: Path) -> None:
    ancestor, parent, child = (tmp_path / label for label in ("ancestor", "parent", "child"))
    write_lexicon(ancestor, {"Qev’rin": "KEV-rin"})
    parent.mkdir()
    write_series_parent(parent, ancestor)
    write_series_parent(child, parent)
    write_characters(child, {"qevrin": "ＱＥＶ'ＲＩＮ", "new": "Neborin"})
    assert pronunciation._draft_names(child) == ["Neborin"]
    pinned = write_lexicon(child, {"Qevʼrin": "keh-VRIN"})
    before = pinned.read_bytes()
    assert ensure_lexicon(child) == {"Qevʼrin": "keh-VRIN"}
    assert pinned.read_bytes() == before
    assert pronounce_text("Qev’rin waits.", child) == "keh-vrin waits."


def test_removing_last_inherited_lexicon_does_not_reuse_previously_bound_audio(tmp_path: Path) -> None:
    from src.audio_synth import line_job_cached

    parent = tmp_path / "parent"
    lexicon = write_lexicon(parent, {"Velari": "veh-LAR-ee"})
    project, script = _project_with_script(tmp_path, None, "Velari waits.")
    write_series_parent(project, parent)
    audio = project / "audio"
    _, paths, old_jobs, _ = plan_chapter(script, audio, project / "voices", {"narrator"})
    _synthesize_line(paths[0], old_jobs[0])
    assert line_job_cached(old_jobs[0])
    lexicon.rename(lexicon.with_suffix(".archived"))
    assert lexicon_digest(project) == ""
    _, _, new_jobs, _ = plan_chapter(script, audio, project / "voices", {"narrator"})
    assert len(new_jobs) == 1 and new_jobs[0]["text"] == "Velari waits."
    assert not line_job_cached(new_jobs[0])
    assert line_job_cached(old_jobs[0])  # the old bytes and receipt have not been touched
    _synthesize_line(paths[0], new_jobs[0])
    assert line_job_cached(new_jobs[0])
    assert not line_job_cached(old_jobs[0])


def _seed_audio_line(project: Path, script: Path, frames: int, spoken: str) -> None:
    from src.audio_synth import write_line_wav

    _, paths, jobs, _ = plan_chapter(script, project / "audio", project / "voices", {"a", "narrator"})
    assert len(jobs) == 1 and jobs[0]["text"] == spoken
    write_line_wav(paths[0], b"\x01\x00" * frames, _Pcm, jobs[0])


def _prepare_synthetic_audiobook(project: Path, parent: Path) -> Path:
    from src import audiobook_cover as cover
    from src.audiobook_cover_test import _ramp
    from src.state import mark_step_complete
    from src.voice_assets_test import prepared_project_at

    prepared_project_at(project)
    write_series_parent(project, parent)
    (project / "chapters").mkdir()
    (project / "chapters" / "00-intro.txt").write_text("Velari Waits by Ada Tester")
    (project / "script").mkdir()
    script = project / "script" / "00-intro.jsonl"
    script.write_text('{"a": "Velari waits."}\n')
    source = _ramp(project / "cover.jpeg", (400, 600))
    prepared = cover.prepare_source_art(source, project / cover.SOURCE_SQUARE_NAME, size=512)
    art = _ramp(project / cover.ART_NAME, (512, 512))
    generated = cover.compose_cover(art, project / cover.COVER_NAME, "Velari Waits", "Ada Tester")
    binding = cover.cover_binding(title="Velari Waits", author="Ada Tester", source=source, prepared=prepared,
                                  art=art, cover=generated, seed=7, prompt="synthetic art provenance")
    (project / cover.BINDING_NAME).write_text(json.dumps(binding))
    asset = project / "authored.wav"
    make_tone_wav(asset, seconds=2.2)
    entry = {"path": asset.name, "sha256": hashlib.sha256(asset.read_bytes()).hexdigest()}
    (project / "music_assets.json").write_text(json.dumps({"version": 1, "intro_bed": entry, "chapter_marker": entry}))
    for step in ("extract", "characters", "voices_desc", "voices_clone", "scripts", "audio", "m4b"):
        mark_step_complete(project, step)
    return script


def test_audiobook_pipeline_completed_steps_and_authored_mix_refresh(tmp_path: Path, capsys) -> None:
    from src.audio_synth import wav_duration
    from src.m4b_assemble import (
        PRONUNCIATION_M4B_RECEIPT,
        apply_intro_bed,
        assemble_m4b,
    )
    from src.pipeline import run_audiobook_pipeline

    project, parent = tmp_path / "child", tmp_path / "parent"
    write_lexicon(parent, {"Velari": "veh-LAR-ee"})
    script = _prepare_synthetic_audiobook(project, parent)
    source = tmp_path / "synthetic.txt"
    source.write_text("Velari waits.\n")
    _seed_audio_line(project, script, 24000, "veh-lar-ee waits.")
    m4b = run_audiobook_pipeline(source, project)
    assert "Synthesized 1 audio segments" in capsys.readouterr().out
    intro = project / "audio" / "00-intro.wav"
    receipt = project / "intro_bed_receipt.json"
    assert wav_duration(intro) == 1.0
    mix_before = receipt.read_bytes()
    m4b_before = m4b.read_bytes()
    mtime = m4b.stat().st_mtime_ns
    assert run_audiobook_pipeline(source, project) == m4b
    assert "Audio already synthesized" in capsys.readouterr().out
    assert m4b.stat().st_mtime_ns == mtime
    assert receipt.read_bytes() == mix_before
    # A parent edit also invalidates an otherwise complete M4B. An explicit
    # assembly refuses until the outgoing chapter audio has been refreshed.
    write_lexicon(parent, {"Velari": "veh-LAIR-ee"})
    with pytest.raises(ValueError, match="stale pronunciation audio"):
        assemble_m4b(project, "Velari Waits", "Ada Tester", require_generated_cover=True)
    assert m4b.read_bytes() == m4b_before
    assert receipt.read_bytes() == mix_before
    _seed_audio_line(project, script, 36000, "veh-lair-ee waits.")
    assert run_audiobook_pipeline(source, project) == m4b
    assert "Synthesized 1 audio segments" in capsys.readouterr().out
    assert wav_duration(intro) == 1.5
    assert m4b.read_bytes() != m4b_before
    mix = json.loads(receipt.read_bytes())
    chapter = json.loads(intro.with_suffix(".timeline.json").read_bytes())
    assert mix["lexicon_digest"] == chapter["lexicon_digest"] == lexicon_digest(project)
    assert mix["input_sha256"] == chapter["raw_audio_sha256"]
    assert mix["mixed_sha256"] == hashlib.sha256(intro.read_bytes()).hexdigest()
    m4b_receipt = json.loads((project / PRONUNCIATION_M4B_RECEIPT).read_bytes())
    assert m4b_receipt["lexicon_digest"] == lexicon_digest(project)
    assert m4b_receipt["chapters"][0][:2] == [intro.name, mix["mixed_sha256"]]
    mtime = m4b.stat().st_mtime_ns
    assert run_audiobook_pipeline(source, project) == m4b
    assert m4b.stat().st_mtime_ns == mtime
    assert json.loads(receipt.read_bytes()) == mix
    assert not (project / LEXICON_FILE).exists()
    # A different WAV with no fresh pronunciation provenance still fails closed.
    make_tone_wav(intro)
    with pytest.raises(ValueError, match="intro does not match its receipt"):
        apply_intro_bed(project)


def test_legacy_finished_wav_without_a_timeline_is_not_replaced(tmp_path: Path) -> None:
    from src import tts_engine
    from src.audio_synth import synthesize_all_chapters

    project, script = _project_with_script(tmp_path, None, "Velari waits.")
    script_dir = project / "script"
    script_dir.mkdir()
    script = script.rename(script_dir / script.name)
    engine = tts_engine.engine_name()
    manifest = "voices.json" if engine == "qwen" else f"{engine}_voices.json"
    (project / manifest).write_text('{"narrator": {}}')
    (project / "voices").mkdir(exist_ok=True)
    audio = project / "audio"
    chapter = audio / f"{script.stem}.wav"
    make_tone_wav(chapter, seconds=0.5)
    wav_before = chapter.read_bytes()
    make_tone_wav(audio / f".lines_{script.stem}" / "00000.wav", seconds=0.1)
    assert synthesize_all_chapters(project) == [chapter]
    assert chapter.read_bytes() == wav_before
    assert json.loads(chapter.with_suffix(".timeline.json").read_bytes())["lines"][0]["text"] == "Velari waits."


def test_plain_m4b_receipt_binds_selected_chapter_bytes(tmp_path: Path) -> None:
    from src.audio_synth import synthesize_all_chapters
    from src.m4b_assemble import PRONUNCIATION_M4B_RECEIPT, assemble_m4b

    project, parent = tmp_path / "child", tmp_path / "parent"
    parent_path = write_lexicon(parent, {"Velari": "veh-LAR-ee"})
    script = _prepare_synthetic_audiobook(project, parent)
    (project / "music_assets.json").unlink()  # this fixture tests plain M4B, not authored assets
    later = script.with_name("01-later.jsonl")
    later.write_text(script.read_text())
    for item in (script, later):
        _seed_audio_line(project, item, 24000, "veh-lar-ee waits.")
    intro, _ = synthesize_all_chapters(project)
    orphan = intro.with_name("00-aaa-orphan.wav")
    make_tone_wav(orphan, seconds=0.4)
    m4b = assemble_m4b(project, "Velari Waits", "Ada Tester", max_chapters=1)
    receipt = project / PRONUNCIATION_M4B_RECEIPT
    before = json.loads(receipt.read_bytes())
    assert [row[0] for row in before["chapters"]] == [intro.name]
    original = m4b.read_bytes()
    # Simulate a completed recovery that changed WAV content at the same digest.
    make_tone_wav(intro, seconds=1.25)
    assert assemble_m4b(project, "Velari Waits", "Ada Tester", max_chapters=1) == m4b
    recovered = json.loads(receipt.read_bytes())
    assert recovered["lexicon_digest"] == before["lexicon_digest"]
    assert recovered["chapters"][0][1] != before["chapters"][0][1]
    assert m4b.read_bytes() != original
    # Removing the lexicon and refreshing only the selected intro does not
    # legitimize unrefreshed later chapters or let them block a limited export.
    parent_path.rename(parent_path.with_suffix(".archived"))
    _seed_audio_line(project, script, 36000, "Velari waits.")
    synthesize_all_chapters(project, max_chapters=1)
    receipt.rename(receipt.with_suffix(".archived"))  # legacy M4B lacking its receipt
    assert assemble_m4b(project, "Velari Waits", "Ada Tester", max_chapters=1) == m4b
    assert json.loads(receipt.read_bytes())["lexicon_digest"] == ""
    with pytest.raises(ValueError, match="stale pronunciation audio"):
        assemble_m4b(project, "Velari Waits", "Ada Tester")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("P-o-l, P O L, P ol, Po-l, P‑o‑l.", "Pohl, Pohl, Pohl, Pohl, Pohl."),
        ("c onnor’s note and Pi e mur.", "Kon-or’s note and Pee-mur."),
        ("Pi\u00ademur spoke.", "Pee-mur spoke."),
        ("P-O-L-X; X-P-O-L; U-S-A.", "P-O-L-X; X-P-O-L; U-S-A."),
        ("A lone figure saw P. Ol.", "A lone figure saw P. Ol."),
        ("Qev-rin spoke; Q e v r i n nodded.", "Keh-vren spoke; kev-rin nodded."),
        ("Auvra told Keln and Elara.", "Auvra told Keln and a-lar-ah."),
    ],
)
def test_fragmented_names_at_narration_boundary(tmp_path: Path, text: str, expected: str) -> None:
    write_lexicon(tmp_path, {
        "Pol": "Pohl", "Connor": "Kon-or", "Piemur": "Pee-mur", "Alone": "Ah-loan",
        "Qevrin": "KEV-rin", "Qev-rin": "Keh-vren",
        "Auvra": "A-W-vra", "Keln": "K E L N", "Elara": "a-LAR-ah",
    })
    assert pronounce_text(text, tmp_path) == expected


def test_fragment_repair_changes_only_spoken_audio_input(tmp_path: Path) -> None:
    script = tmp_path / "01-narration.jsonl"
    source = '{"narrator":"P-o-l called Auvra."}\n{"other":"NASA replied."}\n'
    script.write_text(source, encoding="utf-8")
    write_lexicon(tmp_path, {"Pol": "Pohl", "Auvra": "A-W-vra"})
    _, _, jobs, _ = plan_chapter(script, tmp_path / "audio", tmp_path / "voices", {"narrator", "other"})
    assert [(job["speaker"], job["text"], job["display_text"]) for job in jobs] == [
        ("narrator", "Pohl called Auvra.", "P-o-l called Auvra."),
        ("other", "nasa replied.", "NASA replied."),
    ]
    assert script.read_text(encoding="utf-8") == source


def test_fragment_repair_reuses_only_unchanged_cached_audio(tmp_path: Path) -> None:
    from dataclasses import replace
    from types import SimpleNamespace

    from src.audio_synth import write_line_wav

    script = tmp_path / "01-narration.jsonl"
    script.write_text('{"narrator":"P-o-l arrived."}\n{"narrator":"Everyone waved."}\n', encoding="utf-8")
    write_lexicon(tmp_path, {"Pol": "Pohl"})
    project_audio = (script, tmp_path / "audio", tmp_path / "voices", {"narrator"})
    repaired = pronunciation.resolve_pronunciation(tmp_path)
    old = replace(repaired, fragmented_pattern=None)
    _, _, old_jobs, _ = plan_chapter(*project_audio, pronunciation=old)
    params = SimpleNamespace(sampwidth=2, nchannels=1, framerate=24000, nframes=200)
    for job in old_jobs:
        write_line_wav(job["output_path"], b"\x01\x00" * 200, params, job)
    _, _, new_jobs, _ = plan_chapter(*project_audio, pronunciation=repaired)
    assert [job["text"] for job in new_jobs] == ["Pohl arrived."]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Dragonsdawn ch.10 prose: a word plus the article "a" is not the name Lessa
        ("much less a trace of it", "much less a trace of it"),
        ("Less a dragon than a lizard.", "Less a dragon than a lizard."),
        ("past the manor a mile away", "past the manor a mile away"),
        # genuine damage to the same names is still repaired
        ("L essa smiled.", "less-uh smiled."),
        ("L e s s a smiled.", "less-uh smiled."),
        ("Les\u00adsa smiled.", "less-uh smiled."),
        ("Mano\u00adra waited.", "muh-nor-uh waited."),
    ],
)
def test_fragment_repair_leaves_article_prose_alone(tmp_path: Path, text: str, expected: str) -> None:
    write_lexicon(tmp_path, {"Lessa": "LESS-uh", "Manora": "muh-NOR-uh"})
    assert pronounce_text(text, tmp_path) == expected

@pytest.mark.parametrize("source", ["Jaxom", "J-A-X-om", "Jax om", "Ja xom", "Ja xo m", "jax om"])
def test_uppercase_stress_and_all_known_internal_breaks_are_spoken_as_name(tmp_path: Path, source: str) -> None:
    path = write_lexicon(tmp_path, {"Jaxom": "JAX-om"})
    before = path.read_bytes()
    assert pronounce_text(source, tmp_path) == "jaxom"
    assert path.read_bytes() == before


def test_plain_tts_uses_no_uppercase_runs_only_final_speech_is_changed(tmp_path: Path) -> None:
    write_lexicon(tmp_path, {"Jaxom": "JAX-om", "Menolly": "MEH-nol-lee", "Qevrin": "teh-GEL-an",
                             "Auvra": "A-W-vra", "Keln": "K E L N"})
    authored = "Jaxom, Menolly, Qevrin, Auvra, Keln; NASA JAXom ÉÉ I."
    expected = "jaxom, meh-nol-lee, teh-gel-an, Auvra, Keln; nasa jaxom éé I."
    script = tmp_path / "01-chapter.jsonl"
    source = json.dumps({"narrator": authored}) + "\n"
    script.write_text(source)
    _, _, jobs, meta = plan_chapter(script, tmp_path / "audio", tmp_path / "voices", {"narrator"})
    assert jobs[0]["text"] == expected
    assert jobs[0]["display_text"] == meta[0]["text"] == authored
    assert script.read_text() == source
    # Single ordinary capitals and all lowercase prose remain unchanged.
    assert pronounce_text("A woman said I know.", tmp_path) == "A woman said I know."


def test_cast_display_names_without_lexicon_repair_only_unambiguous_names(tmp_path: Path) -> None:
    write_characters(tmp_path, {"jaxom": "Jaxom", "lessa": "Lessa", "inside": "Inside",
                                "marsha": "Marsha", "mar": "Mar"})
    text = "Jax om and Ja xom; much less a trace; in side; Mar sha; NASA."
    assert pronounce_text(text, tmp_path) == "jaxom and jaxom; much less a trace; in side; Mar sha; nasa."
    assert pronounce_text("Jaxom and lower case prose.", tmp_path) == "Jaxom and lower case prose."


def test_inherited_cast_plain_spelling_is_only_used_for_fragments(tmp_path: Path) -> None:
    parent, child = tmp_path / "parent", tmp_path / "child"
    write_characters(parent, {"jaxom": "Jaxom"})
    write_series_parent(child, parent)
    assert pronounce_text("Jax om; Jaxom.", child) == "jaxom; Jaxom."


def test_v4_uppercase_line_receipt_replans_only_changed_speech(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from src.audio_synth import write_line_wav
    script = tmp_path / "01-chapter.jsonl"
    script.write_text('{"narrator":"Jaxom."}\n{"narrator":"Everyone waved."}\n{"narrator":"NASA."}\n')
    write_lexicon(tmp_path, {"Jaxom": "JAX-om"})
    args = (script, tmp_path / "audio", tmp_path / "voices", {"narrator"})
    _, paths, jobs, _ = plan_chapter(*args)
    params = SimpleNamespace(sampwidth=2, nchannels=1, framerate=24000, nframes=200)
    old_texts = ["JAX-om.", "Everyone waved.", "NASA."]
    for job, prior in zip(jobs, old_texts, strict=True):
        write_line_wav(job["output_path"], b"\x01\x00" * 200, params,
                       {**job, "text": prior, "lexicon_digest": "a" * 64})
    before = [path.read_bytes() for path in paths]
    _, _, pending, _ = plan_chapter(*args)
    assert [job["text"] for job in pending] == ["jaxom.", "nasa."]
    assert [path.read_bytes() for path in paths] == before


def test_no_lexicon_global_case_requires_line_and_chapter_provenance(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from src.audio_synth import (
        _chapter_cache_current,
        _publish_chapter,
        spoken_lexicon,
        write_line_wav,
    )
    script = tmp_path / "01-chapter.jsonl"
    script.write_text('{"narrator":"NASA."}\n{"narrator":"Ordinary prose."}\n')
    args = (script, tmp_path / "audio", tmp_path / "voices", {"narrator"})
    chapter, paths, jobs, meta = plan_chapter(*args)
    params = SimpleNamespace(sampwidth=2, nchannels=1, framerate=24000, nframes=200)
    for path in paths:
        write_line_wav(path, b"\x01\x00" * 200, params)
    write_line_wav(chapter, b"\x01\x00" * 400, params)
    pronunciation_module = pronunciation.resolve_pronunciation(tmp_path)
    assert not _chapter_cache_current(chapter, "", allow_missing_timeline=True, script=script,
                                      pronunciation=pronunciation_module)
    _, _, jobs, meta = plan_chapter(*args)
    assert [job["text"] for job in jobs] == ["nasa."]
    write_line_wav(paths[0], b"\x01\x00" * 200, params, jobs[0])
    _publish_chapter(chapter, paths, meta, "", spoken_lexicon(script, pronunciation_module))
    assert _chapter_cache_current(chapter, "", script=script, pronunciation=pronunciation_module)
    assert not plan_chapter(*args)[2]

def test_previous_chapter_fingerprint_carries_only_identical_whole_speech(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from src.audio_synth import (
        _carry_unaffected_chapter,
        spoken_lexicon,
        write_line_wav,
    )
    write_lexicon(tmp_path, {"Jaxom": "JAX-om", "Lambda": "Lam-da"})
    current = pronunciation.resolve_pronunciation(tmp_path)
    params = SimpleNamespace(sampwidth=2, nchannels=1, framerate=24000, nframes=200)
    cases = [
        ("unchanged", "Lambda waited.", [["Lambda", "Lam-da"]], True),
        ("lexicon-case", "Jaxom waited.", [["Jaxom", "JAX-om"]], False),
        ("global-case", "NASA waited.", [], False),
        ("name-join", "Jax om waited.", [], False),
    ]
    for label, text, previous_replacements, carry in cases:
        script = tmp_path / f"{label}.jsonl"
        script.write_text(json.dumps({"narrator": text}) + "\n")
        chapter = tmp_path / f"{label}.wav"
        write_line_wav(chapter, b"\x01\x00" * 200, params)
        prior_hash = hashlib.sha256(b"pronounce-match-v3\0pronounce-render-v4\0")
        prior_hash.update(json.dumps(previous_replacements).encode())
        timeline = chapter.with_suffix(".timeline.json")
        old = {"lexicon_digest": "a"*64, "spoken_lexicon_sha256": prior_hash.hexdigest()}
        timeline.write_text(json.dumps(old))
        original_wav = chapter.read_bytes()
        _carry_unaffected_chapter(chapter, script, current)
        result = json.loads(timeline.read_text())
        if carry:
            assert result["lexicon_digest"] == current.digest
            assert result["spoken_lexicon_sha256"] == spoken_lexicon(script, current)
        else:
            assert result == old
        assert chapter.read_bytes() == original_wav
