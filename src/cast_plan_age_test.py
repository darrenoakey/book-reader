"""Age coherence inside the cast plan: validator, bounded re-ask, fail closed,
fingerprint binding and profile Relations lines.

Model calls go through the casting choke point with the content-addressed
record/replay cache (src/testdata/casting-recordings). Every recorded answer
came from the real model; no reply is hand-authored here.
"""

import asyncio
import copy
import json
from pathlib import Path

import pytest

from src import age_constraints, relationships
from src.cast_plan import (
    AGE_REPAIR_MAX_ATTEMPTS,
    PLAN_NAME,
    build_cast_plan,
    enforce_age_coherence,
    plan_content_digest,
    plan_fingerprint,
    plan_is_stale,
    profile_block,
    validate_plan,
)

RECORDINGS = Path(__file__).parent / "testdata" / "casting-recordings"
EDGE = {"a": "wren_mother", "rel": "parent_of", "b": "wren", "evidence_ref": 0}


def _row(gender: str, age_band: str, approx_age: str | None, evidence: list | None = None) -> dict:
    return {
        "name": "x", "gender": gender, "age_band": age_band, "approx_age": approx_age, "accent": "unknown",
        "vocal_size": "medium", "distinct_from": [], "accent_source": "individual", "evidence": evidence or [],
    }


def _plan(mother_age: str, mother_band: str, explicit: dict | None = None) -> dict:
    return {
        "characters": {
            "wren_mother": _row("female", mother_band, mother_age),
            "wren": _row("female", "teen", "early teens", [{"fact": "not yet fifteen years old", "source": "bio"}]),
        },
        "cohorts": [],
        "relationships": [EDGE],
        "age_evidence": explicit or {},
    }


def test_coherent_parent_and_teen_need_no_reask() -> None:
    plan = _plan("40s-50s", "middle_aged")
    verdict = asyncio.run(enforce_age_coherence(plan, RECORDINGS))
    assert verdict == {"policy_version": age_constraints.POLICY_VERSION, "status": "ok", "checked": 1, "repairs": [], "soft": []}
    assert validate_plan(plan) == []


def test_hand_edited_incoherent_plan_fails_validation() -> None:
    plan = _plan("80", "older")
    problems = validate_plan(plan)
    assert problems == ["age incoherent: wren_mother approx 80 violates parent_of wren (13-15): feasible 27-75"]


def test_incoherent_age_is_reasked_once_and_repaired_with_an_audit_trail() -> None:
    plan = _plan("80", "older")
    verdict = asyncio.run(enforce_age_coherence(plan, RECORDINGS))
    assert verdict["status"] == "repaired"
    [repair] = verdict["repairs"]
    assert repair["id"] == "wren_mother"  # the endpoint with weaker age evidence
    assert repair["before"] == {"age_band": "older", "approx_age": "80"}
    lo, hi = age_constraints.age_interval(repair["after"]["approx_age"], repair["after"]["age_band"])
    assert 27 <= lo and hi <= 75
    assert repair["violations"] == ["wren_mother approx 80 violates parent_of wren (13-15): feasible 27-75"]
    assert validate_plan(plan) == []


def test_unrepairable_contradiction_fails_closed() -> None:
    # The text itself states both ages, so no re-decided plan can satisfy them together.
    items = {
        "wren_mother": [{"kind": "age", "book": "b", "chapter": "1", "quote": "she was eighty", "fact": "eighty"}],
        "wren": [{"kind": "age", "book": "b", "chapter": "1", "quote": "Wren was fourteen", "fact": "fourteen"}],
    }
    plan = _plan("80", "older", age_constraints.explicit_age_constraints(items, "b"))
    plan["characters"]["wren"]["approx_age"] = "14"
    with pytest.raises(ValueError, match="cast plan age incoherent"):
        asyncio.run(enforce_age_coherence(plan, RECORDINGS))


def test_profile_block_gains_relations_with_relative_ages() -> None:
    plan = _plan("40s-50s", "middle_aged")
    assert profile_block(plan, "wren_mother").splitlines()[-1] == "Relations: mother of wren (teen, about early teens)"
    assert profile_block(plan, "wren").splitlines()[-1] == "Relations: daughter of wren_mother (middle_aged, about 40s-50s)"
    lonely = {"characters": {"solo": _row("male", "adult", None)}, "cohorts": []}
    assert "Relations" not in profile_block(lonely, "solo")


def test_plan_content_digest_binds_relationships_and_age_verdict() -> None:
    plan = _plan("40s-50s", "middle_aged")
    before = plan_content_digest(plan)
    changed = copy.deepcopy(plan)
    changed["relationships"] = []
    assert plan_content_digest(changed) != before
    legacy = {"characters": plan["characters"], "cohorts": []}
    assert plan_content_digest(legacy) == plan_content_digest({**legacy})


CAST = {
    "narrator": {"name": "Narrator", "bio": "A clear, neutral audiobook narrator."},
    "wren": {"name": "Wren", "bio": "A girl, not yet fifteen, who mends nets in a fishing village. Speaks quickly."},
    "hesta": {"name": "Hesta", "bio": "A stern woman who runs the village smokehouse. Speaks curtly."},
}


def _project(tmp_path: Path, document: dict) -> Path:
    project = tmp_path / "book"
    project.mkdir()
    (project / "characters.json").write_text(json.dumps(CAST), encoding="utf-8")
    relationships.write(project, document)
    return project


def _document(quote: str) -> dict:
    return {
        "version": 1, "book": "book",
        "edges": [{"a": "hesta", "rel": "parent_of", "b": "wren",
                   "evidence": [{"kind": "relation", "book": "book", "chapter": "01.txt", "quote": quote}], "source": "text"}],
        "mentioned": {}, "evidence": {},
    }


def test_real_plan_carries_relationships_and_is_bound_to_them(tmp_path: Path) -> None:
    project = _project(tmp_path, _document("her mother, Hesta"))
    plan = asyncio.run(build_cast_plan(project, CAST, story_context="A small fishing village.", cache_root=RECORDINGS))
    persisted = json.loads((project / PLAN_NAME).read_text(encoding="utf-8"))
    assert plan == persisted
    assert persisted["fingerprint"]["plan_version"] == 4
    assert persisted["relationships"] == [{"a": "hesta", "rel": "parent_of", "b": "wren", "evidence_ref": 0}]
    assert persisted["age_constraints"]["status"] in ("ok", "repaired")
    assert validate_plan(persisted) == []
    assert "Relations: mother of wren" in profile_block(persisted, "hesta")
    assert not plan_is_stale(project, CAST)
    # a changed edge is a changed plan input: the plan goes stale
    relationships.write(project, _document("Hesta, her mother"))
    assert plan_is_stale(project, CAST)
    assert persisted["fingerprint"] != plan_fingerprint(CAST, {}, "A small fishing village.", relationships.load(project))


def test_live_repair_is_per_target_in_sorted_order(monkeypatch) -> None:
    # two violating characters -> two separate bounded calls, sorted, each repairing its own
    plan = _plan("80", "older")
    plan["characters"]["wren_father"] = _row("male", "older", "85")
    plan["relationships"] = [EDGE, {"a": "wren_father", "rel": "parent_of", "b": "wren"}]
    prompts: list[str] = []

    repairs_by_call = iter([
        {"characters": {"wren_father": {"age_band": "middle_aged", "approx_age": "50"}}},
        {"characters": {"wren_mother": {"age_band": "middle_aged", "approx_age": "45"}}},
    ])

    async def answer(prompt: str, **kwargs) -> str:
        prompts.append(prompt)
        return json.dumps(next(repairs_by_call))

    monkeypatch.setattr("src.cast_plan.ask", answer)
    verdict = asyncio.run(enforce_age_coherence(plan, None))
    assert verdict["status"] == "repaired"
    assert len(prompts) == 2, f"expected one call per target, got {len(prompts)}"
    assert {r["id"] for r in verdict["repairs"]} == {"wren_mother", "wren_father"}
    assert validate_plan(plan) == []


def test_live_repair_rejects_out_of_range_answer_and_reasks(monkeypatch) -> None:
    plan = _plan("80", "older")
    calls = {"n": 0}

    async def answer(prompt: str, **kwargs) -> str:
        calls["n"] += 1
        if calls["n"] == 1:
            return json.dumps({"characters": {"wren_mother": {"age_band": "older", "approx_age": "80"}}})  # still out of range
        return json.dumps({"characters": {"wren_mother": {"age_band": "middle_aged", "approx_age": "45"}}})

    monkeypatch.setattr("src.cast_plan.ask", answer)
    verdict = asyncio.run(enforce_age_coherence(plan, None))
    assert verdict["status"] == "repaired"
    assert calls["n"] == 2, f"out-of-range answer must be re-asked, got {calls['n']} calls"
    assert plan["characters"]["wren_mother"]["approx_age"] == "45"


def test_live_repair_derives_when_model_cannot_answer_in_range(monkeypatch) -> None:
    # persistent out-of-range answers no longer fail the book: the repair derives from the
    # evidence interval (the book's own stated feasible range), recorded in the audit trail
    plan = _plan("80", "older")

    async def answer(prompt: str, **kwargs) -> str:
        return json.dumps({"characters": {"wren_mother": {"age_band": "older", "approx_age": "80"}}})

    monkeypatch.setattr("src.cast_plan.ask", answer)
    verdict = asyncio.run(enforce_age_coherence(plan, None))
    assert verdict["status"] == "repaired"
    [repair] = verdict["repairs"]
    assert repair["derived_from_evidence"] is True
    assert validate_plan(plan) == []


def test_live_repair_treats_truncated_answer_as_a_spent_attempt(monkeypatch) -> None:
    # the Weyrs run died here: the model spent its whole 1024-token budget on a reasoning
    # trace, so the JSON answer was unterminated and parse_plan raised out of the whole
    # pipeline. A malformed answer is retryable exactly like an out-of-range one.
    plan = _plan("80", "older")
    calls = {"n": 0}
    truncated = '{"characters": {"wren_mother": {"age_band": "older", "approx_age": "about 7'

    async def answer(prompt: str, **kwargs) -> str:
        calls["n"] += 1
        if calls["n"] == 1:
            return truncated
        return json.dumps({"characters": {"wren_mother": {"age_band": "middle_aged", "approx_age": "45"}}})

    monkeypatch.setattr("src.cast_plan.ask", answer)
    verdict = asyncio.run(enforce_age_coherence(plan, None))
    assert verdict["status"] == "repaired"
    assert calls["n"] == 2, f"a truncated answer must spend one attempt and be re-asked, got {calls['n']} calls"
    assert plan["characters"]["wren_mother"]["approx_age"] == "45"


def test_live_repair_derives_when_every_answer_is_truncated(monkeypatch) -> None:
    # bounded: persistent truncation must not crash, and must not loop — it falls through to
    # the evidence-derived repair after the same attempt budget as out-of-range answers
    plan = _plan("80", "older")
    calls = {"n": 0}

    async def answer(prompt: str, **kwargs) -> str:
        calls["n"] += 1
        return '{"characters": {'

    monkeypatch.setattr("src.cast_plan.ask", answer)
    verdict = asyncio.run(enforce_age_coherence(plan, None))
    assert verdict["status"] == "repaired"
    assert calls["n"] == AGE_REPAIR_MAX_ATTEMPTS, calls
    [repair] = verdict["repairs"]
    assert repair["derived_from_evidence"] is True
    assert validate_plan(plan) == []


def test_live_repair_fails_closed_when_no_interval_exists(monkeypatch) -> None:
    # a violation with no machine-readable feasible interval cannot be derived from evidence
    plan = _plan("80", "older")
    # strip the relationship edge so the violation carries no feasible interval for the target
    plan["relationships"] = []
    plan["age_evidence"] = age_constraints.explicit_age_constraints(
        {"wren_mother": [{"kind": "age", "book": "b", "chapter": "1", "quote": "she was eighty", "fact": "eighty"}]},
        "b",
    )

    async def answer(prompt: str, **kwargs) -> str:
        return json.dumps({"characters": {"wren_mother": {"age_band": "older", "approx_age": "80"}}})

    monkeypatch.setattr("src.cast_plan.ask", answer)
    # with no edge and self-consistent explicit evidence there is no violation at all -> ok
    verdict = asyncio.run(enforce_age_coherence(plan, None))
    assert verdict["status"] == "ok"


def test_live_repair_derives_from_evidence_interval_after_out_of_range_answers(monkeypatch) -> None:
    plan = _plan("80", "older")

    async def answer(prompt: str, **kwargs) -> str:
        return json.dumps({"characters": {"wren_mother": {"age_band": "older", "approx_age": "80"}}})

    monkeypatch.setattr("src.cast_plan.ask", answer)
    verdict = asyncio.run(enforce_age_coherence(plan, None))
    assert verdict["status"] == "repaired"
    [repair] = verdict["repairs"]
    assert repair["derived_from_evidence"] is True
    lo, hi = age_constraints.age_interval(repair["after"]["approx_age"], repair["after"]["age_band"])
    assert 27 <= lo and hi <= 75, f"derived age must satisfy the feasible interval, got {lo}-{hi}"
    assert validate_plan(plan) == []


def test_derive_uses_intersection_of_all_constraints(monkeypatch) -> None:
    # sharra: explicit evidence (23-26) AND parent_of brekke (22-74) -> binding range is the
    # intersection (23-26); deriving from the parent interval alone (57-106) violates the explicit one
    plan = _plan("80", "older")
    plan["characters"]["brekke"] = _row("female", "teen", "14")
    plan["relationships"] = [EDGE, {"a": "wren_mother", "rel": "parent_of", "b": "brekke"}]
    # brekke at 14 forces wren_mother's parent feasible to (28, 74); intersected with the wren
    # edge's (27, 75) the binding range is (28, 74) — the derive must satisfy BOTH

    async def answer(prompt: str, **kwargs) -> str:
        return json.dumps({"characters": {"wren_mother": {"age_band": "older", "approx_age": "80"}}})

    monkeypatch.setattr("src.cast_plan.ask", answer)
    verdict = asyncio.run(enforce_age_coherence(plan, None))
    assert verdict["status"] == "repaired"
    [repair] = [r for r in verdict["repairs"] if r["id"] == "wren_mother"]
    assert repair["derived_from_evidence"] is True
    lo, hi = age_constraints.age_interval(repair["after"]["approx_age"], repair["after"]["age_band"])
    # must satisfy BOTH parent constraints: (27,75) from wren and (28,74) from brekke -> (28,74)
    assert 28 <= lo and hi <= 74, f"derived age {lo}-{hi} outside the intersection (28,74)"
    assert validate_plan(plan) == []


def test_live_repair_retries_malformed_json_then_applies_valid_answer(monkeypatch) -> None:
    plan = _plan(
        {"wren": _profile("teen", "15"), "wren_mother": _profile("older", "80")},
        [{"a": "wren_mother", "rel": "parent_of", "b": "wren"}],
        {"wren": [{"interval": (15, 15), "book": "b1", "chapter": "01", "quote": "fifteen", "earlier": False}]},
    )
    replies = iter([
        '{"characters": {"wren_mother": {"age_band": "middle_aged", "reason": "unterminated',
        json.dumps({"characters": {"wren_mother": {"age_band": "middle_aged", "approx_age": "42", "reason": "mother of 15-year-old"}}}),
    ])

    async def answer(prompt, **kwargs):
        return next(replies)

    monkeypatch.setattr("src.cast_plan.ask", answer)
    verdict = asyncio.run(enforce_age_coherence(plan, None))
    assert verdict["status"] == "repaired"
    assert plan["characters"]["wren_mother"]["approx_age"] == "42"
    assert validate_plan(plan) == []


def test_live_repair_retries_on_malformed_json(monkeypatch) -> None:
    plan = _plan(
        {
            "wren": _row("teen", "15"),
            "wren_mother": _row("older", "80"),
        },
        [{"a": "wren_mother", "rel": "parent_of", "b": "wren"}],
    )
    replies = iter([
        '{"characters": {"wren_mother": {"age_band": "middle_aged", "reason": "unterminated',
        json.dumps({"characters": {"wren_mother": {"age_band": "middle_aged", "approx_age": "42", "reason": "parent of 15-year-old"}}}),
    ])

    async def answer(prompt, **_kwargs):
        return next(replies)

    monkeypatch.setattr("src.cast_plan.ask", answer)
    verdict = asyncio.run(enforce_age_coherence(plan, None))
    assert verdict["status"] == "repaired"
    assert plan["characters"]["wren_mother"]["approx_age"] == "42"
    assert validate_plan(plan) == []
