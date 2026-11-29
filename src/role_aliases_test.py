"""Possessor-scoped role labels resolved only from verified relationship edges."""

import json
from pathlib import Path

import pytest

from src import role_aliases

RELATIONS = {
    "version": 1,
    "edges": [
        {"a": "mavi", "rel": "parent_of", "b": "menolly", "evidence": [], "source": "text"},
        {"a": "yanus", "rel": "parent_of", "b": "menolly", "evidence": [], "source": "text"},
        {"a": "mavi", "rel": "parent_of", "b": "sella", "evidence": [], "source": "text"},
        {"a": "menolly", "rel": "sibling_of", "b": "sella", "evidence": [], "source": "text"},
    ],
    "mentioned": {},
    "evidence": {},
}
GENDERS = {"mavi": "female", "yanus": "male", "menolly": "female", "sella": "female"}
NAMES = {"mavi": ["Mavi"], "yanus": ["Yanus"], "menolly": ["Menolly"], "sella": ["Sella"], "pona": ["Pona"]}


@pytest.fixture
def aliases() -> dict:
    return role_aliases.build(RELATIONS, GENDERS)


def test_her_mother_resolves_to_the_parent_given_the_edge(aliases: dict) -> None:
    assert role_aliases.resolve_role_label(aliases, "mother", "menolly") == "mavi"
    assert role_aliases.resolve_role_phrase(aliases, "her mother", NAMES, possessor="menolly") == "mavi"
    assert role_aliases.resolve_role_phrase(aliases, "Menolly\u2019s father", NAMES) == "yanus"
    assert role_aliases.resolve_role_label(aliases, "daughter", "mavi") is None  # two daughters: ambiguous


def test_role_label_without_evidence_stays_unresolved(aliases: dict) -> None:
    assert role_aliases.resolve_role_phrase(aliases, "her mother", NAMES, possessor="pona") is None
    assert role_aliases.resolve_role_phrase(aliases, "my father", NAMES) is None
    empty = role_aliases.build({"edges": [], "mentioned": {}, "evidence": {}}, {})
    assert role_aliases.resolve_role_phrase(empty, "her mother", NAMES, possessor="menolly") is None


def test_unknown_owner_gender_never_guesses_mother_or_father() -> None:
    aliases = role_aliases.build(RELATIONS, {})
    assert role_aliases.resolve_role_label(aliases, "mother", "menolly") is None
    assert role_aliases.resolve_role_label(aliases, "parent", "sella") == "mavi"


def test_two_owners_in_scope_fail_to_bind(aliases: dict) -> None:
    two_mothers = role_aliases.build(
        {"edges": [*RELATIONS["edges"], {"a": "pona_mother", "rel": "parent_of", "b": "pona"}]},
        {**GENDERS, "pona_mother": "female"},
    )
    assert role_aliases.resolve_role_phrase(two_mothers, "her mother", NAMES, possessor="menolly") == "mavi"
    assert role_aliases.resolve_role_phrase(two_mothers, "her mother", NAMES, scene_ids=["menolly", "pona"]) is None


def test_scoped_names_offer_pronoun_forms_only_when_unambiguous(aliases: dict) -> None:
    scoped = role_aliases.scoped_role_names(aliases, ["menolly"], NAMES, GENDERS)
    assert "Her Mother" in scoped["mavi"] and "Menolly's Mother" in scoped["mavi"]
    assert "His Mother" not in scoped["mavi"]
    assert "Her Father" in scoped["yanus"]
    both = role_aliases.scoped_role_names(aliases, ["menolly", "sella"], NAMES, GENDERS)
    # menolly and sella are each other's sister: "her sister" names two people
    assert "Her Sister" not in both.get("menolly", []) and "Sella's Sister" in both["menolly"]


def test_gender_comes_from_the_plan_or_a_single_gender_bio() -> None:
    characters = {"a": {"bio": "A stout woman."}, "b": {"bio": "He and she argue."}, "c": {"bio": ""}}
    plan = {"characters": {"c": {"gender": "male"}}}
    assert role_aliases.genders_from(characters, plan) == {"a": "female", "b": "unknown", "c": "male"}


def test_table_round_trips_and_binds_the_relations_digest(tmp_path: Path, aliases: dict) -> None:
    role_aliases.write(tmp_path, aliases)
    assert role_aliases.load(tmp_path) == aliases
    changed = role_aliases.build({**RELATIONS, "edges": RELATIONS["edges"][:1]}, GENDERS)
    assert changed["relations_sha256"] != aliases["relations_sha256"]
    (tmp_path / role_aliases.ROLE_ALIASES_NAME).write_text(json.dumps({"version": 0}))
    with pytest.raises(ValueError, match="role alias table"):
        role_aliases.load(tmp_path)
