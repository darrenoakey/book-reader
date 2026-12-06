"""Deterministic age-coherence tests: interval parsing, the policy table,
explicit book-scoped age evidence, re-ask target choice and relation lines.

Pure functions only; no model calls exist in this module.
"""

import pytest

from src.age_constraints import (
    AGE_BAND_RANGES,
    age_interval,
    check,
    explicit_age_constraints,
    hard,
    numeric_age,
    parse_age_text,
    reask_targets,
    relation_lines,
)

PARENT = [{"a": "mother_x", "rel": "parent_of", "b": "teen_y"}]


def _entry(age_band: str, approx_age: str | None, gender: str = "unknown", evidence: list | None = None) -> dict:
    return {"age_band": age_band, "approx_age": approx_age, "gender": gender, "evidence": evidence or []}


# ##################################################################
# interval parsing
@pytest.mark.parametrize(
    ("text", "interval"),
    [
        ("40s-50s", (40, 59)),
        ("early teens", (13, 15)),
        ("late teens", (17, 19)),
        ("mid 14s", (14, 14)),
        ("60s+", (60, 120)),
        ("mid 40s", (43, 46)),
        ("late 30s", (36, 39)),
        ("early 20s", (20, 23)),
        ("around 50", (47, 53)),
        ("over 60", (61, 120)),
        ("not fifteen Turns old", (0, 14)),
        ("fourteen", (14, 14)),
        ("twenty-two", (22, 22)),
        ("14 years old", (14, 14)),
        ("in her fifties", (50, 59)),
        ("80", (80, 80)),
    ],
)
def test_parse_age_text(text: str, interval: tuple[int, int]) -> None:
    assert parse_age_text(text) == interval


@pytest.mark.parametrize(
    "text",
    [
        "",
        None,
        "unknown",
        "elderly",
        "she often sang alone",
        "his manner soldierly and confident for one relatively young.",
        "the one ten full Turns ago that had then sent her",
        "not the youngster of fifteen Turns ago",
        "twenty years ago he left the harbor",
    ],
)
def test_parse_age_text_states_no_age(text) -> None:
    assert parse_age_text(text) is None


def test_parse_age_text_keeps_explicit_one_year_old() -> None:
    assert parse_age_text("one year old") == (1, 1)
    assert parse_age_text("one-year-old infant") == (1, 1)


def test_age_interval_falls_back_to_the_band_then_unbounded() -> None:
    assert age_interval("mid 30s", "adult") == (33, 36)
    assert age_interval(None, "teen") == AGE_BAND_RANGES["teen"]
    assert age_interval("unknown", "unknown") == (0, 120)


def test_numeric_age_keeps_its_contract() -> None:
    assert numeric_age("40s-50s") == 50
    assert numeric_age("fifties") == 55
    assert numeric_age("unknown") is None
    # a spelled-out age is concrete
    assert numeric_age("nineteen") == 19
    assert numeric_age("about twenty-two") == 22


# ##################################################################
# relation rules
def test_eighty_year_old_mother_of_a_teen_violates_with_the_feasible_interval() -> None:
    characters = {"mother_x": _entry("older", "80", "female"), "teen_y": _entry("teen", "early teens", "female")}
    violations = check(characters, PARENT)
    assert len(violations) == 1
    assert violations[0].message == "mother_x approx 80 violates parent_of teen_y (13-15): feasible 27-75"
    assert violations[0].feasible == {"mother_x": (27, 75), "teen_y": (20, 66)}


def test_coherent_parent_and_teen_pass() -> None:
    characters = {"mother_x": _entry("middle_aged", "40s-50s", "female"), "teen_y": _entry("teen", "early teens")}
    assert check(characters, PARENT) == []


def test_parent_too_young_violates() -> None:
    characters = {"mother_x": _entry("teen", "16"), "teen_y": _entry("teen", "14")}
    assert hard(check(characters, PARENT))


@pytest.mark.parametrize(
    ("rel", "a_age", "b_age", "ok"),
    [
        ("grandparent_of", "60", "10", True),
        ("grandparent_of", "35", "10", False),
        ("sibling_of", "30", "12", True),
        ("sibling_of", "40", "12", False),
        ("spouse_of", "50", "25", True),
        ("spouse_of", "70", "25", False),
        ("aunt_uncle_of", "10", "18", True),
        ("aunt_uncle_of", "5", "18", False),
    ],
)
def test_policy_table(rel: str, a_age: str, b_age: str, ok: bool) -> None:
    characters = {"a": _entry("unknown", a_age), "b": _entry("unknown", b_age)}
    assert (check(characters, [{"a": "a", "rel": rel, "b": "b"}]) == []) is ok


def test_mentor_rule_is_soft() -> None:
    characters = {"a": _entry("teen", "15"), "b": _entry("older", "70")}
    violations = check(characters, [{"a": "a", "rel": "mentor_of", "b": "b"}])
    assert violations and all(v.soft for v in violations) and hard(violations) == []


def test_unknown_ages_place_no_constraint() -> None:
    characters = {"mother_x": _entry("unknown", None), "teen_y": _entry("teen", "14")}
    assert check(characters, PARENT) == []


# ##################################################################
# explicit, book-scoped age evidence
def _age_item(book: str, quote: str, fact: str) -> dict:
    return {"kind": "age", "book": book, "chapter": "01.txt", "quote": quote, "fact": fact}


def test_explicit_age_from_a_later_book_never_leaks_backwards() -> None:
    items = {"teen_y": [_age_item("book2", "she was twenty now", "twenty")]}
    assert explicit_age_constraints(items, "book1", ["book1", "book2"]) == {}


def test_explicit_age_from_an_earlier_book_widens_by_elapsed_and_slack() -> None:
    items = {"teen_y": [_age_item("book1", "not yet fifteen", "not yet fifteen")]}
    found = explicit_age_constraints(items, "book2", ["book1", "book2"], {"book1": 2})
    assert found["teen_y"][0]["interval"] == (0, 21) and found["teen_y"][0]["earlier"] is True


def test_planned_age_contradicting_this_books_explicit_age_violates() -> None:
    explicit = explicit_age_constraints({"teen_y": [_age_item("b", "she was fourteen", "fourteen")]}, "b")
    violations = check({"teen_y": _entry("young_adult", "early 20s")}, [], explicit)
    assert [v.kind for v in violations] == ["explicit"]
    assert "feasible 14" in violations[0].message


def test_unplanned_relative_with_a_stated_age_still_bounds_the_planned_one() -> None:
    explicit = explicit_age_constraints({"mother_x": [_age_item("b", "a woman of forty", "forty")]}, "b")
    violations = check({"teen_y": _entry("young_adult", "30")}, PARENT, explicit)
    assert [v.ids for v in violations] == [("mother_x", "teen_y")]


def test_non_age_evidence_kinds_are_ignored() -> None:
    items = {"teen_y": [{"kind": "speaking_voice", "book": "b", "chapter": "1", "quote": "a 40s rasp", "fact": "40s"}]}
    assert explicit_age_constraints(items, "b") == {}


# ##################################################################
# re-ask targets
def test_reask_targets_the_endpoint_with_weaker_age_evidence() -> None:
    characters = {
        "mother_x": _entry("older", "80"),
        "teen_y": _entry("teen", "14", evidence=[{"fact": "fourteen years old", "source": "bio"}]),
    }
    assert reask_targets(characters, check(characters, PARENT)) == ["mother_x"]


def test_reask_targets_both_when_evidence_is_equal() -> None:
    characters = {"mother_x": _entry("older", "80"), "teen_y": _entry("teen", "14")}
    assert reask_targets(characters, check(characters, PARENT)) == ["mother_x", "teen_y"]


# ##################################################################
# relation lines
def test_relation_lines_carry_the_relatives_planned_age() -> None:
    characters = {
        "mother_x": _entry("middle_aged", "40s-50s", "female"),
        "teen_y": _entry("teen", "early teens", "female"),
    }
    assert relation_lines(characters, PARENT, "mother_x") == ["mother of teen_y (teen, about early teens)"]
    assert relation_lines(characters, PARENT, "teen_y") == ["daughter of mother_x (middle_aged, about 40s-50s)"]


def test_disjoint_same_book_evidence_collapses_to_latest_chapter() -> None:
    # Jaxom ages during the book: 14 in ch5, early 20s in ch11, early 30s in ch20.
    # No single casting age satisfies all three; the binding constraint is the latest
    # chapter's evidence, with the superseded items recorded for provenance.
    items = {
        "jaxom": [
            {"kind": "age", "book": "b", "chapter": "05-chapter_iv.txt", "quote": "not yet fifteen", "fact": "not yet fifteen"},
            {"kind": "age", "book": "b", "chapter": "11-chapter_x.txt", "quote": "young Lord Jaxom", "fact": "early 20s"},
            {"kind": "age", "book": "b", "chapter": "20-chapter_xx.txt", "quote": "raced to Ruth", "fact": "early 30s"},
        ]
    }
    out = explicit_age_constraints(items, "b")
    assert len(out["jaxom"]) == 1
    [binding] = out["jaxom"]
    assert binding["chapter"] == "20-chapter_xx.txt"
    assert binding["interval"] == (30, 33)
    assert len(binding["timeline_superseded"]) == 2
    assert {s["chapter"] for s in binding["timeline_superseded"]} == {"05-chapter_iv.txt", "11-chapter_x.txt"}


def test_overlapping_same_book_evidence_is_kept() -> None:
    items = {
        "wren": [
            {"kind": "age", "book": "b", "chapter": "01-chapter_i.txt", "quote": "not yet fifteen", "fact": "not yet fifteen"},
            {"kind": "age", "book": "b", "chapter": "03-chapter_iii.txt", "quote": "fourteen", "fact": "fourteen"},
        ]
    }
    out = explicit_age_constraints(items, "b")
    assert len(out["wren"]) == 2, "overlapping evidence is simultaneous and must be kept"
    assert all("timeline_superseded" not in entry for entry in out["wren"])


def test_edge_contradicting_explicit_stated_age_is_dropped() -> None:
    # sharra: explicit stated mid-20s (23-26); parent_of brekke (43-46) would require 57-106.
    # The stated age is direct evidence; the parent edge (mis-extracted from a baking quote)
    # is dropped with a soft note instead of failing the book.
    characters = {
        "sharra": {"name": "x", "gender": "female", "age_band": "young_adult", "approx_age": "mid 20s",
                   "accent": "unknown", "vocal_size": "medium", "distinct_from": [], "accent_source": "individual", "evidence": []},
        "brekke": {"name": "x", "gender": "female", "age_band": "adult", "approx_age": "43-46",
                   "accent": "unknown", "vocal_size": "medium", "distinct_from": [], "accent_source": "individual", "evidence": []},
    }
    edges = [{"a": "sharra", "rel": "parent_of", "b": "brekke"}]
    explicit = explicit_age_constraints(
        {"sharra": [{"kind": "age", "book": "b", "chapter": "17-chapter_xvi.txt", "quote": "my brother's Lord Holder", "fact": "mid-20s"}]},
        "b",
    )
    violations = check(characters, edges, explicit)
    hard_violations = [v for v in violations if not v.soft]
    assert hard_violations == [], f"explicit stated age must outrank the edge constraint: {hard_violations}"
    soft = [v for v in violations if v.soft]
    assert len(soft) == 1 and soft[0].kind == "edge_superseded"


def test_edge_consistent_with_explicit_age_still_enforced() -> None:
    # a normal parent/child edge with no explicit-evidence conflict is still enforced
    characters = {
        "mother": {"name": "x", "gender": "female", "age_band": "older", "approx_age": "80",
                   "accent": "unknown", "vocal_size": "medium", "distinct_from": [], "accent_source": "individual", "evidence": []},
        "child": {"name": "x", "gender": "female", "age_band": "teen", "approx_age": "14",
                  "accent": "unknown", "vocal_size": "medium", "distinct_from": [], "accent_source": "individual", "evidence": []},
    }
    edges = [{"a": "mother", "rel": "parent_of", "b": "child"}]
    violations = check(characters, edges, {})
    assert len([v for v in violations if not v.soft]) == 1
