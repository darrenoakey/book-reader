"""Deterministic verification, merge and remap of extracted relationships.

The model's answer is fixed input data here (the gate under test is the
deterministic verifier, not the model); no model call exists in this module.
"""

import json
from pathlib import Path

import pytest

from src import relationships
from src.character_analysis import (
    apply_canonical_map,
    dedup_canonical_map,
    merge_relationship_info,
)
from src.data_recovery import RecoveryLedger

CHAPTER = (
    "Menolly watched the boats. \u201cGo help your mother,\u201d said Yanus. "
    "Her mother, Mavi, was not pleased. Menolly was not yet fifteen Turns old. "
    "Sella giggled; Petiron hummed."
)


def _parsed(**sections) -> dict:
    base = {
        "characters": {
            "menolly": {"name": "Menolly", "voice": "girl", "look": ""},
            "yanus": {"name": "Yanus", "voice": "man", "look": ""},
            "sella": {"name": "Sella", "voice": "girl", "look": ""},
        },
        "mentioned": {"mavi": {"name": "Mavi"}},
    }
    base.update(sections)
    return base


def test_quoted_relation_is_verified_with_curly_and_whitespace_folding() -> None:
    parsed = _parsed(relations=[{"subject": "mavi", "relation": "parent_of", "object": "menolly", "quote": "Her  mother, Mavi"}])
    found = relationships.verify_chapter(parsed, CHAPTER, "03.txt")
    assert found["relations"] == [{"a": "mavi", "rel": "parent_of", "b": "menolly", "quote": "Her  mother, Mavi", "chapter": "03.txt"}]
    assert found["mentioned"] == {"mavi": {"name": "Mavi"}}
    assert found["rejected"] == []


@pytest.mark.parametrize(
    ("relation", "code"),
    [
        ({"subject": "mavi", "relation": "parent_of", "object": "menolly", "quote": "Mavi loved her daughter"}, "relation_unverified"),
        ({"subject": "mavi", "relation": "parent_of", "object": "menolly", "quote": "Sella giggled"}, "relation_unverified"),
        ({"subject": "mavi", "relation": "cousin_of", "object": "menolly", "quote": "Her mother, Mavi"}, "relation_kind_unknown"),
        ({"subject": "ghost", "relation": "parent_of", "object": "menolly", "quote": "Her mother, Mavi"}, "relation_endpoint_unknown"),
        ({"subject": "mavi", "relation": "parent_of", "object": "menolly"}, "relation_unverified"),
        ("not an object", "relation_malformed"),
    ],
)
def test_unverifiable_relation_is_rejected_with_a_code(relation, code: str) -> None:
    found = relationships.verify_chapter(_parsed(relations=[relation]), CHAPTER, "03.txt")
    assert found["relations"] == [] and [r["code"] for r in found["rejected"]] == [code]


def test_symmetric_relations_are_stored_in_one_direction() -> None:
    parsed = _parsed(relations=[{"subject": "sella", "relation": "sibling_of", "object": "menolly", "quote": "Sella giggled"}])
    found = relationships.verify_chapter(parsed, CHAPTER + " Sella and Menolly are sisters.", "03.txt")
    assert found["relations"] == []
    parsed["relations"][0]["quote"] = "Sella and Menolly are sisters"
    found = relationships.verify_chapter(parsed, CHAPTER + " Sella and Menolly are sisters.", "03.txt")
    assert [(r["a"], r["b"]) for r in found["relations"]] == [("menolly", "sella")]


def test_age_evidence_attaches_only_to_the_person_the_quote_is_about() -> None:
    good = {"subject": "menolly", "kind": "age", "fact": "not yet fifteen", "quote": "Menolly was not yet fifteen Turns old"}
    # the quote is about somebody else: attaching it to yanus is a misattribution
    wrong = {"subject": "yanus", "kind": "age", "fact": "not yet fifteen", "quote": "Menolly was not yet fifteen Turns old"}
    fabricated = {"subject": "menolly", "kind": "age", "fact": "twelve", "quote": "Menolly was twelve"}
    found = relationships.verify_chapter(_parsed(evidence=[good, wrong, fabricated]), CHAPTER, "03.txt")
    assert [e["subject"] for e in found["evidence"]] == ["menolly"]
    assert sorted(r["code"] for r in found["rejected"]) == ["evidence_unverified", "evidence_unverified"]


def test_merge_unions_edges_caps_quotes_and_keeps_provenance() -> None:
    edge = {"a": "mavi", "rel": "parent_of", "b": "menolly"}
    results = [
        {"relations": [{**edge, "quote": f"q{i}", "chapter": f"{i:02d}.txt"}], "evidence": [], "mentioned": {}, "rejected": []}
        for i in range(5)
    ]
    document, issues = relationships.merge(results, "book")
    assert issues == []
    assert len(document["edges"]) == 1
    evidence = document["edges"][0]["evidence"]
    assert len(evidence) == relationships.MAX_QUOTES
    assert evidence[0] == {"kind": "relation", "book": "book", "chapter": "00.txt", "quote": "q0"}


def test_contradicting_parent_edges_are_both_quarantined() -> None:
    results = [{
        "relations": [
            {"a": "x", "rel": "parent_of", "b": "y", "quote": "q", "chapter": "1"},
            {"a": "y", "rel": "parent_of", "b": "x", "quote": "q", "chapter": "1"},
            {"a": "x", "rel": "sibling_of", "b": "z", "quote": "q", "chapter": "1"},
        ],
        "evidence": [], "mentioned": {}, "rejected": [],
    }]
    document, issues = relationships.merge(results, "book")
    assert [(e["a"], e["rel"], e["b"]) for e in document["edges"]] == [("x", "sibling_of", "z")]
    assert [i["code"] for i in issues] == ["relation_contradiction", "relation_contradiction"]


def test_dedup_map_rewrites_relationships_and_promotes_mentioned_people() -> None:
    characters = {
        "father": {"name": "Father", "bio": "a man", "look": ""},
        "yanus": {"name": "Yanus", "bio": "a man", "look": ""},
        "menolly": {"name": "Menolly", "bio": "a girl", "look": ""},
    }
    id_map = dedup_canonical_map(characters, [["father", "yanus"]])
    assert id_map == {"father": "father", "yanus": "father"} or id_map == {"father": "yanus", "yanus": "yanus"}
    merged = apply_canonical_map(characters, id_map)
    canonical = id_map["yanus"]
    document = {
        "version": 1, "book": "b",
        "edges": [
            {"a": "yanus", "rel": "parent_of", "b": "menolly", "evidence": [{"kind": "relation", "book": "b", "chapter": "1", "quote": "q1"}], "source": "text"},
            {"a": "father", "rel": "parent_of", "b": "menolly", "evidence": [{"kind": "relation", "book": "b", "chapter": "2", "quote": "q2"}], "source": "text"},
            {"a": "yanus", "rel": "spouse_of", "b": "father", "evidence": [], "source": "text"},
        ],
        "mentioned": {"menolly": {"name": "Menolly"}, "mavi": {"name": "Mavi"}},
        "evidence": {"father": [{"kind": "age", "book": "b", "chapter": "1", "quote": "q", "fact": "fifty"}]},
    }
    out, issues = relationships.remap(document, id_map, merged)
    assert [(e["a"], e["b"]) for e in out["edges"]] == [(canonical, "menolly")]
    assert len(out["edges"][0]["evidence"]) == 2
    assert out["mentioned"] == {"mavi": {"name": "Mavi"}}
    assert list(out["evidence"]) == [canonical]
    assert [i["code"] for i in issues] == ["relation_dropped_after_merge"]


def test_rejections_go_to_the_ledger_and_persist(tmp_path: Path) -> None:
    ledger = RecoveryLedger(tmp_path)
    chapter_result = {
        "characters": {},
        "relationships": {
            "relations": [{"a": "mavi", "rel": "parent_of", "b": "menolly", "quote": "her mother, Mavi", "chapter": "03.txt"}],
            "evidence": [], "mentioned": {"mavi": {"name": "Mavi"}},
            "rejected": [{"code": "relation_unverified", "item": {"quote": "made up"}, "chapter": "03.txt"}],
        },
    }
    document = merge_relationship_info([chapter_result], "book", ledger)
    relationships.write(tmp_path, document)
    assert relationships.load(tmp_path) == document
    assert [row["code"] for row in ledger.entries()] == ["relation_unverified"]


def test_load_fails_closed_on_a_wrong_version_file(tmp_path: Path) -> None:
    assert relationships.load(tmp_path)["edges"] == []
    (tmp_path / relationships.RELATIONSHIPS_NAME).write_text(json.dumps({"version": 99, "edges": []}))
    with pytest.raises(ValueError, match="relationships document"):
        relationships.load(tmp_path)


def test_plan_edges_keep_planned_pairs_and_aged_relatives() -> None:
    document = {
        "edges": [
            {"a": "mavi", "rel": "parent_of", "b": "menolly"},
            {"a": "petiron", "rel": "grandparent_of", "b": "menolly"},
            {"a": "x", "rel": "sibling_of", "b": "y"},
        ],
        "evidence": {"petiron": [{"kind": "age", "quote": "q", "fact": "eighty"}]},
    }
    edges = relationships.plan_edges(document, {"mavi", "menolly"})
    assert [(e["a"], e["b"], e["evidence_ref"]) for e in edges] == [("mavi", "menolly", 0), ("petiron", "menolly", 1)]


BELL = (
    "A woman emerged from behind the bell, carrying a lamp. She was perhaps thirty. "
    "Her name was sewn inside the cuff. Nell.\n\n"
    "\u201cChildren?\u201d\n\n\u201cI\u2019m nineteen.\u201d\n\n\u201cI was eighteen.\u201d\n\n"
    "Below the scaffold, Nell was trying to get her mother\u2019s leg out.\n\n"
    "Mara, her mother, said nothing. Her daughter Nell laughed."
)


def _bell(**sections) -> dict:
    base = {
        "characters": {
            "nell": {"name": "Nell", "voice": "woman", "look": ""},
            "mara": {"name": "Mara", "voice": "woman", "look": ""},
            "ista": {"name": "Ista", "voice": "woman", "look": ""},
        },
    }
    base.update(sections)
    return base


@pytest.mark.parametrize(
    ("subject", "obj", "quote", "kept"),
    [
        # the possessive refers back to the named person: Nell is the CHILD
        ("nell", "mara", "Nell was trying to get her mother\u2019s leg out.", False),
        ("mara", "nell", "Nell was trying to get her mother\u2019s leg out.", True),
        # apposition: the named person IS the kin noun
        ("mara", "nell", "Mara, her mother, said nothing.", True),
        ("nell", "mara", "Mara, her mother, said nothing.", False),
        ("mara", "nell", "Her daughter Nell laughed.", True),
        ("nell", "mara", "Her daughter Nell laughed.", False),
    ],
)
def test_parent_direction_follows_the_quote_grammar(subject: str, obj: str, quote: str, kept: bool) -> None:
    relation = {"subject": subject, "relation": "parent_of", "object": obj, "quote": quote}
    found = relationships.verify_chapter(_bell(relations=[relation]), BELL, "07.txt")
    if kept:
        assert [(r["a"], r["b"]) for r in found["relations"]] == [(subject, obj)]
    else:
        assert found["relations"] == [] and [r["code"] for r in found["rejected"]] == ["relation_direction_contradicted"]


def test_existing_apposition_direction_is_unchanged() -> None:
    reversed_claim = {"subject": "menolly", "relation": "parent_of", "object": "mavi", "quote": "Her mother, Mavi"}
    found = relationships.verify_chapter(_parsed(relations=[reversed_claim]), CHAPTER, "03.txt")
    assert [r["code"] for r in found["rejected"]] == ["relation_direction_contradicted"]


def test_spoken_past_age_is_not_a_current_age() -> None:
    past = {"subject": "mara", "kind": "age", "fact": "eighteen", "quote": "\u201cI was eighteen.\u201d"}
    unquoted = {"subject": "mara", "kind": "age", "fact": "eighteen", "quote": "I was eighteen."}
    present = {"subject": "ista", "kind": "age", "fact": "nineteen", "quote": "\u201cI\u2019m nineteen.\u201d"}
    narrated = {"subject": "nell", "kind": "age", "fact": "perhaps thirty", "quote": "Nell. She was perhaps thirty."}
    narrated["quote"] = "She was perhaps thirty."
    found = relationships.verify_chapter(_bell(evidence=[past, unquoted, present, narrated]), BELL, "02.txt")
    assert [(e["subject"], e["fact"]) for e in found["evidence"]] == [("ista", "nineteen"), ("nell", "perhaps thirty")]
    assert [r["code"] for r in found["rejected"]] == ["evidence_past_age", "evidence_past_age"]


def test_first_person_narration_age_outside_dialogue_is_kept() -> None:
    text = "I was nineteen that summer, and Ista was the only name I had."
    item = {"subject": "ista", "kind": "age", "fact": "nineteen", "quote": "I was nineteen that summer"}
    found = relationships.verify_chapter(_bell(evidence=[item]), text, "01.txt")
    assert [e["fact"] for e in found["evidence"]] == ["nineteen"]


BELL_CH1 = (
    "He also checked her work twice, though she was nineteen now and had found faults he missed. "
    "She had been eleven when a casting mold burst. Ista woke with her cheek on a coil of rope. "
    "At eleven she could pour. Twelve years ago Tavit's teacher went below. "
    "Ista was eleven when the mold burst. She walked at ten paces from the pit."
)


@pytest.mark.parametrize(
    ("quote", "fact", "code"),
    [
        ("though she was nineteen now", "nineteen", None),
        ("She had been eleven when a casting mold burst.", "eleven", "evidence_past_age"),
        ("Ista was eleven when the mold burst.", "eleven", "evidence_past_age"),
        ("At eleven she could pour.", "eleven", "evidence_past_age"),
        # a quote that states no age cannot carry an inferred age
        ("Ista woke with her cheek on a coil of rope", "young adult or early 30s (inferred from context)", "evidence_no_stated_age"),
        # the fact must be what the quote says
        ("though she was nineteen now", "early 30s", "evidence_fact_unsupported"),
    ],
)
def test_age_evidence_must_state_a_current_age(quote: str, fact: str, code: str | None) -> None:
    item = {"subject": "ista", "kind": "age", "fact": fact, "quote": quote}
    found = relationships.verify_chapter(_bell(evidence=[item]), BELL_CH1, "01.txt")
    if code is None:
        assert [e["fact"] for e in found["evidence"]] == [fact]
    else:
        assert found["evidence"] == [] and [r["code"] for r in found["rejected"]] == [code]


def test_distance_after_at_is_not_a_past_age() -> None:
    item = {"subject": "ista", "kind": "age", "fact": "nineteen", "quote": "though she was nineteen now"}
    text = BELL_CH1
    found = relationships.verify_chapter(_bell(evidence=[item]), text, "01.txt")
    assert [e["fact"] for e in found["evidence"]] == ["nineteen"]
    assert not relationships._past_age("She walked at ten paces from the pit.", text)
