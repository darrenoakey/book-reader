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
