"""Series biography + explicit speaking-voice precedence.

Every character, name and sentence here is an invented fixture. Nothing in
the implementation knows any of them, and no test feeds a vocal range to the
code: the range arrives only through extraction from the fixture's text.
"""

import asyncio
import json
import wave
from pathlib import Path

import pytest

from src import narrator_voice
from src.cast_plan import (
    apply_narrator_profile,
    apply_stated_voice,
    build_cast_plan_sync,
    profile_block,
    validate_plan,
)
from src.character_analysis import analyze_characters_sync
from src.series_bio import (
    BIO_NAME,
    biography_for,
    load,
    record_characters,
    record_evidence,
    series_chain,
    stated_voice,
    stated_voice_map,
    store_path,
)
from src.series_voices import inherited_descriptions, set_series_parent
from src.voice_acoustic import description_violations
from src.voice_description import _voice_description_for_one
from src.voice_evidence import KIND, LOW, registers

RECORDINGS = Path(__file__).parent / "testdata" / "casting-recordings"


def _wav(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x00" * 3200)


# ##################################################################
# production fixture
# a finished earlier book: voices + breeze manifest are what makes a
# production usable as a series parent
def _production(root: Path, characters: dict, descriptions: dict) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "characters.json").write_text(json.dumps(characters, indent=2), encoding="utf-8")
    (root / "voices.json").write_text(
        json.dumps({cid: {"description": d} for cid, d in descriptions.items()}, indent=2), encoding="utf-8"
    )
    manifest = {}
    for cid, desc in descriptions.items():
        _wav(root / "voices" / f"{cid}.wav")
        manifest[cid] = {"ref_wav": f"voices/{cid}.wav", "ref_text": "A short reference line.", "description": desc}
    (root / "breeze_voices.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return root


def _item(book: str, chapter: str, quote: str, kind: str = KIND, **extra) -> dict:
    return {"book": book, "chapter": chapter, "quote": quote, "kind": kind, **extra}


# ##################################################################
# test b: one identity across books, per-book provenance, no forward leak
def test_same_character_merges_with_per_book_provenance(tmp_path: Path) -> None:
    book1 = _production(tmp_path / "Saga_01", {"corvin_ashby": {"name": "Corvin Ashby"}}, {"narrator": "n", "corvin_ashby": "d"})
    book2 = tmp_path / "Saga_02"
    set_series_parent(book2, book1)
    record_characters(book1, {"corvin_ashby": {"names": ["Corvin Ashby"], "evidence": [
        _item("Saga_01", "01-chapter_1", "Corvin was nineteen that spring.", kind="age"),
    ]}})
    # book 2's analysis chose a different local id; the exact name links it
    canonical = record_evidence(book2, "corvin", [
        _item("Saga_02", "04-chapter_4", "Corvin, now thirty, spoke in a gravelly bass.", kind="age"),
        {"chapter": "04-chapter_4", "quote": "Corvin spoke in a gravelly bass.", "kind": KIND, "aspect": "pitch"},
    ], names=["Corvin Ashby"])
    assert canonical == "corvin_ashby"
    assert store_path(book2) == book1.resolve() / BIO_NAME
    assert [p.name for p in series_chain(book2)] == ["Saga_01", "Saga_02"]

    later = biography_for(book2, "corvin")
    assert later["id"] == "corvin_ashby"
    assert [(i["book"], i["kind"]) for i in later["evidence"]] == [("Saga_01", "age"), ("Saga_02", "age"), ("Saga_02", KIND)]
    # the item recorded without a book was stamped with its own production
    assert all(set(i) >= {"book", "chapter", "quote", "kind"} for i in later["evidence"])

    earlier = biography_for(book1, "corvin_ashby")
    assert [i["book"] for i in earlier["evidence"]] == ["Saga_01"]
    assert stated_voice(book1, "corvin_ashby", {"corvin_ashby": {"name": "Corvin Ashby"}}) == []

    # chronology is append-only and idempotent
    record_evidence(book2, "corvin", [_item("Saga_02", "04-chapter_4", "Corvin, now thirty, spoke in a gravelly bass.", kind="age")])
    assert len(load(book2)["characters"]["corvin_ashby"]["evidence"]) == 3


def test_no_fuzzy_identity_and_provenance_required(tmp_path: Path) -> None:
    book1 = _production(tmp_path / "Saga_01", {"corvin_ashby": {"name": "Corvin Ashby"}}, {"narrator": "n", "corvin_ashby": "d"})
    record_characters(book1, {"corvin_ashby": {"names": ["Corvin Ashby"], "evidence": []}})
    book2 = tmp_path / "Saga_02"
    set_series_parent(book2, book1)
    # a merely similar name is a different identity: never guessed
    assert record_evidence(book2, "corvin_ash", [], names=["Corvin Ash"]) == "corvin_ash"
    with pytest.raises(ValueError, match="provenance"):
        record_evidence(book2, "corvin_ash", [{"book": "Saga_02", "quote": "no chapter", "kind": KIND}])


# ##################################################################
# a sequel's own statement wins; otherwise the latest earlier book's
def test_stated_voice_inherits_latest_earlier_book_only(tmp_path: Path) -> None:
    book1 = _production(tmp_path / "Saga_01", {"corvin_ashby": {"name": "Corvin Ashby"}}, {"narrator": "n", "corvin_ashby": "d"})
    record_characters(book1, {"corvin_ashby": {"names": ["Corvin Ashby"], "evidence": [
        _item("Saga_01", "02-chapter_2", "Corvin spoke in a gravelly bass.", aspect="pitch"),
    ]}})
    book2 = _production(tmp_path / "Saga_02", {"corvin_ashby": {"name": "Corvin Ashby"}}, {"narrator": "n", "corvin_ashby": "d"})
    set_series_parent(book2, book1)
    book3 = tmp_path / "Saga_03"
    set_series_parent(book3, book2)
    cast = {"corvin_ashby": {"name": "Corvin Ashby"}}
    assert [i["book"] for i in stated_voice(book2, "corvin_ashby", cast)] == ["Saga_01"]
    record_characters(book3, {"corvin_ashby": {"names": ["Corvin Ashby"], "evidence": [
        _item("Saga_03", "01-chapter_1", "Corvin's voice had gone thin and high.", aspect="pitch"),
    ]}})
    # book 2 never sees book 3's statement
    assert [i["book"] for i in stated_voice(book2, "corvin_ashby", cast)] == ["Saga_01"]
    own = {"corvin_ashby": {"name": "Corvin Ashby", "voice_evidence": [
        {"chapter": "05-chapter_5", "quote": "Corvin murmured in a soft tenor.", "kind": KIND, "aspect": "pitch"},
    ]}}
    assert [i["book"] for i in stated_voice(book2, "corvin_ashby", own)] == ["Saga_02"]


# ##################################################################
# test d: a stated register rejects a conflicting inherited description
# through the existing path; unrelated characters keep inheriting
def test_explicit_clue_rejects_only_the_conflicting_inherited_description(tmp_path: Path) -> None:
    parent = _production(
        tmp_path / "Saga_01",
        {"corvin_ashby": {"name": "Corvin Ashby"}, "mira_holt": {"name": "Mira Holt"}},
        {
            "narrator": "A warm measured voice.",
            "corvin_ashby": "A man in his forties with a light, high-pitched, reedy voice.",
            "mira_holt": "A woman in her thirties with a warm, clear voice.",
        },
    )
    child = tmp_path / "Saga_02"
    set_series_parent(child, parent)
    characters = {
        "narrator": {"name": "Narrator"},
        "corvin_ashby": {"name": "Corvin Ashby", "voice_evidence": [
            {"chapter": "04-chapter_4", "quote": "His voice was a gravelly bass that filled the room.", "kind": KIND, "aspect": "pitch"},
        ]},
        "mira_holt": {"name": "Mira Holt"},
    }
    plan = {"characters": {
        "corvin_ashby": {"gender": "male", "age_band": "middle_aged", "accent": "unknown", "vocal_size": "light", "evidence": []},
        "mira_holt": {"gender": "female", "age_band": "adult", "accent": "unknown", "vocal_size": "medium", "evidence": []},
    }}
    apply_stated_voice(plan, stated_voice_map(child, characters))
    corvin = plan["characters"]["corvin_ashby"]
    assert corvin["vocal_size"] == "rich"
    assert corvin["stated_voice"][0]["quote"] == "His voice was a gravelly bass that filled the room."
    assert "stated_voice" not in plan["characters"]["mira_holt"]

    inherited = inherited_descriptions(child, characters, plan)
    assert sorted(inherited) == ["mira_holt"]
    report = json.loads((child / "series_voices_report.json").read_text(encoding="utf-8"))
    assert any("book text states a low" in p for p in report["designed_fresh_conflicts"]["corvin_ashby"])
    assert "mira_holt" not in report["designed_fresh_conflicts"]


# ##################################################################
# test e: the narrator is a separate global default this feature never touches
def test_narrator_default_is_unchanged(tmp_path: Path) -> None:
    project = tmp_path / "Saga_01"
    project.mkdir()
    # even a (wrongly) attributed clue on the narrator never reaches its profile
    characters = {
        "narrator": {"name": "Narrator", "voice_evidence": [
            {"chapter": "c1", "quote": "a shrill soprano", "kind": KIND, "aspect": "pitch"},
        ]},
    }
    assert stated_voice_map(project, characters) == {}
    plan = {"characters": {"narrator": {"name": "Narrator", "gender": "female", "age_band": "teen", "approx_age": None,
                                        "accent": "x", "vocal_size": "light", "distinct_from": [], "evidence": []}}, "cohorts": []}
    apply_stated_voice(plan, {"narrator": characters["narrator"]["voice_evidence"]})
    apply_narrator_profile(plan)
    assert validate_plan(plan) == []
    assert "stated_voice" not in plan["characters"]["narrator"]
    assert "Stated voice" not in profile_block(plan, "narrator")
    assert narrator_voice.DEFAULT_NARRATOR_VOICE == narrator_voice.NEWSREADER
    _, entry = asyncio.run(_voice_description_for_one("narrator", characters["narrator"], plan, None, project))
    assert entry["description"] == narrator_voice.description(narrator_voice.resolve_for_project(project))


# ##################################################################
# tests a + c end-to-end through the real model (recorded): book 2's text
# states a vocal range; extraction, the series biography and the cast plan
# carry it, and the conflicting inherited description is redesigned
BOOK1 = """Corvin Ashby pushed open the door of the ferry house and shook the rain from his coat. He was a tall man of about forty with a close-cut grey beard.

"The river's up again," Corvin said. "We'll not cross tonight."

Mira Holt looked up from the ledger, a slight woman in her thirties with ink on her fingers. "Then we wait," she said. "I'll put the kettle on."

"Wait, then," said Corvin, and sat heavily by the fire.
"""

BOOK2 = """Years later the ferry house was quiet. Corvin Ashby came up the jetty with a lantern. His voice was a gravelly bass that rolled across the water when he called out.

"Is anyone still awake?" Corvin called.

Mira Holt answered from the doorway. "Only me," she said. "Come in out of the wind."

Mira listened to the boats knock together. Old Dunstan, the ferryman, had a thin, high-pitched voice that carried from the far bank.

"Tomorrow we cross," Corvin said.
"""


def _chapters(project: Path, text: str) -> None:
    (project / "chapters").mkdir(parents=True, exist_ok=True)
    (project / "chapters" / "00-intro.txt").write_text("Ferry Tales by A. Writer.", encoding="utf-8")
    (project / "chapters" / "01-chapter_1.txt").write_text(text, encoding="utf-8")


def _id_named(characters: dict, word: str) -> str:
    matches = [cid for cid, info in characters.items() if word in str(info.get("name", ""))]
    assert len(matches) == 1, (word, characters)
    return matches[0]


def test_book_two_stated_range_reaches_cast_plan_real(tmp_path: Path) -> None:
    book1 = tmp_path / "Ferry_01"
    _chapters(book1, BOOK1)
    analyze_characters_sync(book1, "Ferry Tales", "A. Writer", cache_root=RECORDINGS)
    cast1 = json.loads((book1 / "characters.json").read_text(encoding="utf-8"))
    corvin1, mira1 = _id_named(cast1, "Corvin"), _id_named(cast1, "Mira")
    assert not cast1[corvin1].get("voice_evidence")
    (book1 / "voices.json").write_text(json.dumps({
        "narrator": {"description": "A warm measured voice."},
        corvin1: {"description": "A man in his forties with a light, high-pitched, reedy voice."},
        mira1: {"description": "A woman in her thirties with a warm, clear voice."},
    }), encoding="utf-8")
    (book1 / "breeze_voices.json").write_text("{}", encoding="utf-8")

    book2 = tmp_path / "Ferry_02"
    set_series_parent(book2, book1)
    _chapters(book2, BOOK2)
    analyze_characters_sync(book2, "Ferry Tales Two", "A. Writer", cache_root=RECORDINGS)
    cast2 = json.loads((book2 / "characters.json").read_text(encoding="utf-8"))
    corvin, mira = _id_named(cast2, "Corvin"), _id_named(cast2, "Mira")
    assert corvin == corvin1  # the established identity was reused

    quotes = [i["quote"] for i in cast2[corvin]["voice_evidence"]]
    assert any("gravelly bass" in q for q in quotes), cast2[corvin]
    assert all(i["book"] == "Ferry_02" and i["chapter"] == "01-chapter_1" for i in cast2[corvin]["voice_evidence"])
    # test c end-to-end: the high voice belongs to someone else, never to Mira
    assert not any(registers(i["quote"]) for i in cast2[mira].get("voice_evidence", []))
    audit = json.loads((book2 / "voice_evidence.json").read_text(encoding="utf-8"))
    assert corvin in audit["chapters"]["01-chapter_1"]["kept"]

    # one series identity; the book-1 view has no book-2 evidence
    assert [i["book"] for i in biography_for(book2, corvin)["evidence"]] == ["Ferry_02"] * len(quotes)
    assert biography_for(book1, corvin1)["evidence"] == []

    plan = build_cast_plan_sync(book2, cache_root=RECORDINGS)
    row = plan["characters"][corvin]
    assert any("gravelly bass" in i["quote"] for i in row["stated_voice"])
    assert row["vocal_size"] == "rich"
    block = profile_block(plan, corvin)
    assert "Stated voice (from text):" in block and "gravelly bass" in block
    assert "stated_voice_sha256" in plan["fingerprint"]

    inherited_descriptions(book2, cast2, plan)
    report = json.loads((book2 / "series_voices_report.json").read_text(encoding="utf-8"))
    assert corvin not in report["inherited"]
    assert any("book text states a low" in p for p in report["designed_fresh_conflicts"][corvin])
    for other, problems in report["designed_fresh_conflicts"].items():
        if other != corvin:
            assert not any("book text states" in p for p in problems)

    _, fresh = asyncio.run(_voice_description_for_one(corvin, cast2[corvin], plan, RECORDINGS, book2))
    assert LOW in registers(fresh["description"])
    assert description_violations(fresh["description"], row) == []
