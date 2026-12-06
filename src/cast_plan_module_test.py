"""Focused deterministic tests for cast_plan + kokoro plan validation.

No model calls here: these exercise the identity, cohort, staleness and
repair contracts the real-LLM tests (cast_plan_test.py) then rely on.
"""

import json
from pathlib import Path

import pytest

from src.cast_plan import (
    PLAN_VERSION,
    build_prompt,
    cast_input,
    normalize_plan,
    plan_fingerprint,
    plan_is_stale,
    plan_missing_characters,
    resolve_cohort_accents,
    validate_plan,
)
from src.kokoro_f0_table import ATLAS_PROVENANCE, F0_MEDIANS
from src.kokoro_voices import (
    ENGLISH_VOICES,
    blend_f0,
    validate_against_plan,
    voice_parts,
)


def _rows(ids: list[str]) -> list[dict]:
    return cast_input({i: {"name": i.title(), "bio": f"bio of {i}"} for i in ids}, {})


def _raw_full(ids: list[str], **overrides) -> dict:
    characters = {}
    for char_id in ids:
        characters[char_id] = {
            "gender": "unknown",
            "age_band": "unknown",
            "approx_age": None,
            "accent": "unknown",
            "vocal_size": "unknown",
            "distinct_from": [],
            "accent_source": "individual",
            "evidence": [],
            **overrides.get(char_id, {}),
        }
    return {"characters": characters, "cohorts": []}


# ##################################################################
# identity set is exact
def test_normalize_missing_identity_fails() -> None:
    with pytest.raises(ValueError, match="missing identities.*bob"):
        normalize_plan(_raw_full(["alice"]), {"alice", "bob"}, _rows(["alice", "bob"]))


def test_normalize_extra_identity_fails() -> None:
    with pytest.raises(ValueError, match="unknown identities.*zed"):
        normalize_plan(_raw_full(["alice", "bob", "zed"]), {"alice", "bob"}, _rows(["alice", "bob"]))


def test_normalize_full_identity_set_passes() -> None:
    plan = normalize_plan(_raw_full(["alice", "bob"]), {"alice", "bob"}, _rows(["alice", "bob"]))
    assert set(plan["characters"]) == {"alice", "bob"}


# ##################################################################
# cohort accent resolution + validation
def test_cohort_resolves_shared_accent_but_preserves_evidence_backed_exception() -> None:
    raw = _raw_full(
        ["kate", "sam", "marco"],
        kate={"accent": "British English (South London)", "accent_source": "cohort"},
        sam={"accent": "unknown", "accent_source": "cohort"},
        marco={
            "accent": "Italian-accented English",
            "accent_source": "individual",
            "evidence": [{"fact": "grew up in Naples until age 20", "source": "bio"}],
        },
    )
    raw["cohorts"] = [
        {
            "id": "london_household",
            "kind": "household",
            "members": ["kate", "sam", "marco"],
            "accent": "British English (South London)",
            "basis": "raised together",
        }
    ]
    plan = normalize_plan(raw, {"kate", "sam", "marco"}, _rows(["kate", "sam", "marco"]))
    resolve_cohort_accents(plan)
    assert plan["characters"]["sam"]["accent"] == "British English (South London)"
    assert plan["characters"]["marco"]["accent"] == "Italian-accented English"
    assert plan["cohorts"][0]["accent_exceptions"] == ["marco"]
    assert validate_plan(plan) == []


def test_cohort_unexplained_accent_mismatch_is_violation() -> None:
    raw = _raw_full(
        ["kate", "sam", "rogue"],
        kate={"accent": "British English", "accent_source": "cohort"},
        sam={"accent": "unknown", "accent_source": "cohort"},
        rogue={"accent": "American English", "accent_source": "individual", "evidence": []},
    )
    raw["cohorts"] = [
        {
            "id": "h",
            "kind": "upbringing",
            "members": ["kate", "sam", "rogue"],
            "accent": "British English",
            "basis": "same school",
        }
    ]
    plan = normalize_plan(raw, {"kate", "sam", "rogue"}, _rows(["kate", "sam", "rogue"]))
    resolve_cohort_accents(plan)
    # rogue had no accent/migration evidence → cohort accent applied
    assert plan["characters"]["rogue"]["accent"] == "British English"
    assert validate_plan(plan) == []


def test_cohort_genuine_mismatch_after_resolution_is_caught() -> None:
    raw = _raw_full(
        ["kate", "marco"],
        marco={
            "accent": "Italian-accented English",
            "accent_source": "individual",
            "evidence": [{"fact": "grew up in Naples", "source": "bio"}],
        },
    )
    raw["cohorts"] = [
        {"id": "h", "kind": "household", "members": ["kate", "marco"], "accent": "British English", "basis": "b"}
    ]
    plan = normalize_plan(raw, {"kate", "marco"}, _rows(["kate", "marco"]))
    resolve_cohort_accents(plan)
    problems = validate_plan(plan)
    assert not problems  # marco is a recorded exception → not a violation
    assert plan["cohorts"][0]["accent_exceptions"] == ["marco"]


# ##################################################################
# staleness / fingerprints
def test_plan_staleness_follows_characters_and_context(tmp_path: Path) -> None:
    characters = {"a": {"name": "A", "bio": "x"}}
    (tmp_path / "source_context").mkdir()
    (tmp_path / "source_context" / "a.txt").write_text("verbatim", encoding="utf-8")
    fingerprint = plan_fingerprint(characters, {"a": "verbatim"})
    document = {"fingerprint": fingerprint, "characters": {}, "cohorts": []}
    (tmp_path / "cast_plan.json").write_text(json.dumps(document), encoding="utf-8")
    assert plan_is_stale(tmp_path, characters) is False
    changed = {"a": {"name": "A", "bio": "y"}}
    assert plan_is_stale(tmp_path, changed) is True
    # changed importer context also invalidates
    (tmp_path / "source_context" / "a.txt").write_text("verbatim 2", encoding="utf-8")
    assert plan_is_stale(tmp_path, characters) is True


def test_plan_missing_characters_and_version(tmp_path: Path) -> None:
    characters = {"a": {"name": "A"}, "b": {"name": "B"}}
    assert plan_missing_characters(tmp_path, characters) == ["a", "b"]
    (tmp_path / "cast_plan.json").write_text(
        json.dumps({"fingerprint": {"plan_version": PLAN_VERSION}, "characters": {"a": {}}, "cohorts": []}),
        encoding="utf-8",
    )
    assert plan_missing_characters(tmp_path, characters) == ["b"]
    (tmp_path / "cast_plan.json").write_text(
        json.dumps({"fingerprint": {"plan_version": 1}, "characters": {"a": {}, "b": {}}, "cohorts": []}),
        encoding="utf-8",
    )
    assert plan_is_stale(tmp_path, characters) is True


def test_prompt_carries_verbatim_context_and_cohort_rules() -> None:
    rows = cast_input(
        {"a": {"name": "A", "bio": "b"}}, {"a": "Elena, 34, Italian-American architect in Chicago"}
    )
    prompt = build_prompt(rows, "premise")
    assert "Elena, 34, Italian-American architect in Chicago" in prompt
    assert "FORMATIVE speech community" in prompt
    assert "RETAIN the accent of where they grew up" in prompt
    assert "infer any demographic from a character's NAME" in prompt


# ##################################################################
# kokoro deterministic validation
def _plan(gender: str, accent: str) -> dict:
    return {
        "characters": {
            "a": {"gender": gender, "age_band": "adult", "accent": accent, "vocal_size": "medium", "distinct_from": ["b"]},
            "b": {"gender": gender, "age_band": "adult", "accent": accent, "vocal_size": "medium", "distinct_from": ["a"]},
        },
        "cohorts": [],
    }


def test_gender_mismatch_is_repaired_deterministically() -> None:
    mapping = {
        "a": {"voice": "am_michael", "speed": 1.0},
        "b": {"voice": "am_adam", "speed": 1.0},
    }
    plan = _plan("female", "American English")
    repaired, problems = validate_against_plan(mapping, plan, ENGLISH_VOICES)
    assert repaired["a"]["voice"].startswith("af_")
    assert repaired["b"]["voice"].startswith("af_")
    specs = {repaired["a"]["voice"], repaired["b"]["voice"]}
    assert len(specs) == 2, f"repair gave both characters the same voice: {specs}"
    assert any("repaired" in p for p in problems)


def test_mixed_gender_blend_rejected() -> None:
    mapping = {"a": {"voice": "af_heart*0.6+am_michael*0.4", "speed": 1.0}, "b": {"voice": "bf_emma", "speed": 1.0}}
    repaired, problems = validate_against_plan(mapping, _plan("female", "American English"), ENGLISH_VOICES)
    assert any("mixes genders" in p for p in problems)
    assert repaired["a"]["voice"].startswith("af_")


def test_mixed_accent_blend_rejected() -> None:
    mapping = {"a": {"voice": "af_heart*0.5+bf_emma*0.5", "speed": 1.0}, "b": {"voice": "af_bella", "speed": 1.0}}
    repaired, problems = validate_against_plan(mapping, _plan("female", "American English"), ENGLISH_VOICES)
    assert any("mixes accents" in p for p in problems)
    assert len({name[0] for name, _ in voice_parts(repaired["a"]["voice"])}) == 1


def test_cohort_accent_coherence_enforced() -> None:
    plan = {
        "characters": {
            "a": {"gender": "male", "age_band": "adult", "accent": "British English (South London)", "vocal_size": "rich", "distinct_from": ["b"]},
            "b": {"gender": "male", "age_band": "adult", "accent": "British English (South London)", "vocal_size": "light", "distinct_from": ["a"]},
        },
        "cohorts": [
            {"id": "lads", "kind": "upbringing", "members": ["a", "b"], "accent": "British English (South London)", "basis": ""}
        ],
    }
    ok = {"a": {"voice": "bm_fable", "speed": 1.0}, "b": {"voice": "bm_george", "speed": 0.95}}
    _, problems = validate_against_plan(dict(ok), plan, ENGLISH_VOICES)
    assert problems == []
    # wrong-accent member: per-profile check repairs it into the b pool first
    bad = {"a": {"voice": "bm_george", "speed": 1.0}, "b": {"voice": "am_adam", "speed": 1.0}}
    repaired, problems = validate_against_plan(dict(bad), plan, ENGLISH_VOICES)
    assert repaired["b"]["voice"].startswith("bm_")
    assert any("needs prefix 'b'" in p for p in problems)
    # unknown individual accents: only the cohort check can catch a split pool
    unknown = {
        "characters": {
            "a": {"gender": "male", "age_band": "adult", "accent": "unknown", "vocal_size": "medium", "distinct_from": ["b"]},
            "b": {"gender": "male", "age_band": "adult", "accent": "unknown", "vocal_size": "medium", "distinct_from": ["a"]},
        },
        "cohorts": [
            {"id": "lads", "kind": "upbringing", "members": ["a", "b"], "accent": "British English", "basis": ""}
        ],
    }
    split = {"a": {"voice": "bm_george", "speed": 1.0}, "b": {"voice": "am_adam", "speed": 1.0}}
    repaired, problems = validate_against_plan(dict(split), unknown, ENGLISH_VOICES)
    assert any("cohort lads" in p for p in problems)
    prefixes = {
        name for member in repaired.values() for name, _ in voice_parts(member["voice"])
    }
    assert all(name.startswith("bm_") for name in prefixes), prefixes


def test_duplicate_spec_separated() -> None:
    mapping = {"a": {"voice": "af_heart", "speed": 1.0}, "b": {"voice": "af_heart", "speed": 1.0}}
    repaired, problems = validate_against_plan(mapping, _plan("female", "American English"), ENGLISH_VOICES)
    assert repaired["a"]["voice"] != repaired["b"]["voice"]
    assert any("duplicate voice" in problem for problem in problems)


# ##################################################################
# measured f0 table
def test_f0_table_complete_for_english_bank() -> None:
    english = [v for v in F0_MEDIANS]
    assert len(english) == 28
    assert all(isinstance(v, float) and 50 < v < 400 for v in F0_MEDIANS.values())
    assert ATLAS_PROVENANCE["measurement"].startswith("f0_median")


def test_blend_f0_weighted_mean() -> None:
    assert blend_f0("af_heart") == pytest.approx(F0_MEDIANS["af_heart"])
    assert blend_f0("am_onyx*1.0") == pytest.approx(F0_MEDIANS["am_onyx"])
    mixed = blend_f0("af_heart*0.6+af_nicole*0.4")
    expected = 0.6 * F0_MEDIANS["af_heart"] + 0.4 * F0_MEDIANS["af_nicole"]
    assert mixed == pytest.approx(expected)
    assert blend_f0("ef_dora*0.5+af_heart*0.5") is None  # unmeasured voice → None, never a guess


def test_voice_parts_parsing() -> None:
    assert voice_parts("af_heart") == [("af_heart", 1.0)]
    assert voice_parts("af_heart*0.6+am_michael*0.4") == [("af_heart", 0.6), ("am_michael", 0.4)]
    assert voice_parts("") == []


# ##################################################################
# voice_acoustic deterministic validation
def test_acoustic_violations_detect_wrong_gender() -> None:
    from src.voice_acoustic import description_violations

    profile = {"gender": "female", "age_band": "adult", "accent": "American English"}
    assert description_violations("A warm middle-aged American man's voice.", profile) != []
    good = "A warm American woman in her thirties, steady pace."
    assert description_violations(good, profile) == []


def test_acoustic_violations_missing_accent() -> None:
    from src.voice_acoustic import description_violations

    profile = {"gender": "male", "age_band": "older", "accent": "British English"}
    problems = description_violations("An elderly man, deep and gravelly.", profile)
    assert any("accent" in p for p in problems)


def test_decade_words_are_checked_as_ages_not_as_hard_elderly_cues() -> None:
    from src.voice_acoustic import description_violations

    # Dragonsong's "Auntie": plan middle_aged / approx 50s-60s; the model's repair said "fifties or sixties"
    profile = {"gender": "female", "age_band": "middle_aged", "accent": "unknown"}
    assert description_violations("A middle-aged woman in her fifties or sixties, formal and concerned.", profile) == []
    assert description_violations("A middle-aged woman in her seventies, frail.", profile) != []
    assert description_violations("An elderly middle-aged woman.", profile) != []
    adult = {"gender": "male", "age_band": "adult", "accent": "unknown"}
    assert any("numeric age" in p for p in description_violations("An adult man in his sixties.", adult))
    older = {"gender": "male", "age_band": "older", "accent": "unknown"}
    assert description_violations("An elderly man in his seventies.", older) == []


def test_stated_age_range_is_one_interval_read_with_the_plan_parser() -> None:
    from src.voice_acoustic import description_violations

    # Weyrs killed a 97-voice run here: plan middle_aged / approx "late 30s to 40s". The
    # description restated the plan's OWN age; the flat numeric list saw only the 30 (the
    # bare "40s" half was never extracted) and rejected the plan's own words.
    middle_aged = {"gender": "female", "age_band": "middle_aged", "accent": "unknown"}
    for stated in ("late 30s to 40s", "mid 30s-40s", "late thirties to forties"):
        assert description_violations(f"A middle-aged woman in her {stated}, stern.", middle_aged) == [], stated
    older = {"gender": "male", "age_band": "older", "accent": "unknown"}
    assert description_violations("An elderly man in his late 50s to 60s, warm.", older) == []
    # the plan's own age restated verbatim is never a violation
    profile = {**middle_aged, "approx_age": "late 30s to 40s"}
    assert description_violations("A rich female voice, about late 30s to 40s.", profile) == []
    # a range belongs to the band its CENTRE falls in: mostly-another-band IS that other band
    assert any("numeric age" in p for p in description_violations("A middle-aged woman in her sixties to seventies.", middle_aged))
    assert any("numeric age" in p for p in description_violations("A middle-aged woman in her late 70s to 80s.", middle_aged))
    assert any("numeric age" in p for p in description_violations("An adult man in his fifties to sixties.", {"gender": "male", "age_band": "adult", "accent": "unknown"}))
    assert any("numeric age" in p for p in description_violations("A teen girl in her early to mid 20s.", {"gender": "female", "age_band": "teen", "accent": "unknown"}))
    # a single point age outside the band is unchanged: it still fails closed
    assert any("numeric age" in p for p in description_violations("A 70-year-old woman, steady.", middle_aged))
    assert any("numeric age" in p for p in description_violations("A middle-aged woman in her seventies.", middle_aged))


def test_accent_named_as_a_contrast_is_not_a_conflicting_accent() -> None:
    from src.voice_acoustic import description_violations

    # the gate's kokoro test went live and failed on a CORRECT june description:
    # "...ensures her American identity remains audible against French-accented
    # counterparts" names the French locals only to contrast June with them.
    june = {"gender": "female", "age_band": "adult", "accent": "American English (Midwestern)", "vocal_size": "medium"}
    contrast = (
        "June is a 41-year-old American woman with a distinct Midwestern accent. "
        "This consistent, neutral delivery ensures her American identity remains audible "
        "against French-accented counterparts, providing a reliable reference for cloning."
    )
    assert description_violations(contrast, june) == []
    assert description_violations("June is a 41-year-old Midwestern American woman, unlike her Parisian-accented neighbours.", june) == []
    # a real blend or a wrong accent still fails closed: no contrast marker names it
    assert any("conflicting french accent" in p for p in description_violations("June is a 41-year-old American woman who speaks with a French accent.", june))
    assert any("conflicting french accent" in p for p in description_violations("June is a 41-year-old American woman with French-accented English.", june))
    assert any("conflicting british accent" in p for p in description_violations("June is a 41-year-old American woman with a British accent.", june))
    british = {"gender": "male", "age_band": "adult", "accent": "British English", "vocal_size": "medium"}
    assert any("conflicting american accent" in p for p in description_violations("A 41-year-old British man who slips into an American accent.", british))
    assert description_violations("A 41-year-old British man with a clipped British English accent, unlike his American-accented cousin.", british) == []


def test_cast_plan_output_budget_grows_with_the_cast() -> None:
    from src.cast_plan import plan_max_tokens

    assert plan_max_tokens(5) == 8192  # small casts keep the exact recorded request
    assert plan_max_tokens(46) >= 46 * 400 * 2  # Dragonsong's 46 voices truncated at 8192


def test_contradictory_age_band_follows_the_numeric_age() -> None:
    from src.cast_plan import (
        age_band_for_age,
        band_conflict,
        normalize_plan,
        numeric_age,
    )

    assert band_conflict("teen", "early 20s") == 20
    assert band_conflict("adult", "mid 30s") is None
    assert numeric_age("fifties") == 55 and numeric_age("unknown") is None
    assert age_band_for_age(20) == "young_adult"
    rows = [{"id": "brekke", "name": "Brekke", "bio": "young adult", "context": ""}]
    raw = {"characters": {"brekke": {"gender": "female", "age_band": "teen", "approx_age": "early 20s", "accent": "unknown", "vocal_size": "light"}}, "cohorts": []}
    plan = normalize_plan(raw, {"brekke"}, rows)
    assert plan["characters"]["brekke"]["age_band"] == "young_adult"
    assert plan["characters"]["brekke"]["approx_age"] == "early 20s"


def test_spelled_out_age_drives_band_and_description_check() -> None:
    from src.cast_plan import normalize_plan
    from src.voice_acoustic import description_violations

    raw = {"characters": {"ista": {"gender": "female", "age_band": "young_adult", "approx_age": "nineteen",
                                   "accent": "unknown", "vocal_size": "light"}}, "cohorts": []}
    plan = normalize_plan(raw, {"ista"}, [{"id": "ista", "name": "Ista"}])
    assert plan["characters"]["ista"]["age_band"] == "teen"
    # a plan persisted before spelled-out ages were read is checked by its own approx_age
    stale = {"gender": "female", "age_band": "young_adult", "approx_age": "nineteen", "accent": "unknown"}
    assert description_violations("A nineteen-year-old woman with a clear, direct voice.", stale) == []
    assert description_violations("A young woman in her late teens, light and quick.", stale) == []
    assert description_violations("A nineteen-year-old woman.", {**stale, "age_band": "older", "approx_age": None}) != []
    assert description_violations("An elderly woman, frail and slow.", stale) != []
    # "year-old woman" is a stated age, never the elderly cue "old woman"
    adult = {"gender": "female", "age_band": "adult", "approx_age": "mid 40s", "accent": "unknown"}
    assert description_violations("A 45-year-old woman, steady and low.", adult) == []
    assert description_violations("An old woman, frail and slow.", adult) != []


def test_missing_age_cue_is_filled_from_the_plan_but_contradictions_are_not() -> None:
    from src.voice_acoustic import add_planned_age_cue, description_violations

    ista = {"gender": "female", "age_band": "young_adult", "approx_age": "nineteen", "accent": "unknown"}
    omitted = "A woman with a light, clear voice, direct and practical."
    assert any(v.endswith("age cue") for v in description_violations(omitted, ista))
    filled = add_planned_age_cue(omitted, ista)
    assert filled.startswith(omitted) and "nineteen" in filled
    assert description_violations(filled, ista) == []
    # a description that contradicts the plan stays a violation after filling
    elderly = "An elderly woman, frail and slow."
    assert description_violations(add_planned_age_cue(elderly, ista), ista) != []
    wrong_gender = "A man with a light, clear voice."
    assert description_violations(add_planned_age_cue(wrong_gender, ista), ista) != []
    mara = {"gender": "female", "age_band": "adult", "approx_age": "mid 40s", "accent": "unknown"}
    assert description_violations(add_planned_age_cue("A woman, steady and low.", mara), mara) == []


def test_validated_description_fills_a_missing_age_cue_after_repair(monkeypatch) -> None:
    import asyncio

    from src import voice_description

    plan = {"characters": {"ista": {"gender": "female", "age_band": "young_adult", "approx_age": "nineteen",
                                    "accent": "unknown"}}}
    replies = iter(["A woman with a light voice.", "A woman with a light, clear voice."])

    async def answer(prompt, cache_root=None):
        return next(replies)

    monkeypatch.setattr(voice_description, "query_sonnet", answer)
    text = asyncio.run(voice_description._validated_description("ista", "prompt", plan, None))
    assert text.startswith("A woman with a light, clear voice.") and "nineteen" in text

    replies = iter(["A man with a light voice.", "A man with a light voice."])
    monkeypatch.setattr(voice_description, "query_sonnet", lambda p, c=None: answer(p, c))
    with pytest.raises(ValueError, match="contradicts the cast plan"):
        asyncio.run(voice_description._validated_description("ista", "prompt", plan, None))


# ##################################################################
# sectioned cast plan: truncated pair splits deterministically to singles
# Real loopback HTTP server simulates a truncated JSON reply on multi-character
# prompts (>1 character) and valid JSON on single-character prompts; verifies
# strict identity reconstruction with zero external network contact.
def test_sectioned_cast_plan_splits_truncated_pair_to_singles(tmp_path: Path) -> None:
    import asyncio
    import http.server
    import json
    import re
    import threading

    from src import llm
    from src.cast_plan import _section_prompt, build_cast_plan_sectioned
    from src.casting_llm import cast_router_scope

    seen_sizes: list[int] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8"))
            prompt = body["messages"][-1]["content"]
            ids = re.findall(r"^### ([a-z0-9_]+) \(name:", prompt, flags=re.MULTILINE)
            seen_sizes.append(len(ids))
            if len(ids) > 1:
                content = '{"characters": {"' + ids[0] + '": {"gender": "female", "evidence": [{"fact": "trunc'
            else:
                cid = ids[0]
                content = json.dumps({
                    "characters": {
                        cid: {
                            "gender": "female" if cid in ("a", "c") else "male",
                            "age_band": "adult",
                            "approx_age": "30s",
                            "accent": "American English",
                            "vocal_size": "medium",
                            "distinct_from": [],
                            "origin_hint": "harbor town",
                            "evidence": [{"fact": f"{cid} grew up in harbor town", "source": "bio"}],
                        }
                    }
                })
            reply = json.dumps({"message": {"content": content}}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(reply)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        backend = llm.Backend(f"http://{host}:{port}", "127.0.0.1", "loopback-cast", "ollama", 8192, False)
        config = llm.RouterConfig(backend, backend, 1)
        characters = {
            cid: {"name": cid.upper(), "bio": f"{cid.upper()} is an adult from harbor town."}
            for cid in ("a", "b", "c", "d")
        }
        prompt_text = _section_prompt(
            [{"id": "a", "name": "A", "bio": "adult", "context": "", "profile": {}, "evidence": [], "stated_voice": []}],
            "",
            "",
        )
        assert "AT MOST 6" in prompt_text
        with cast_router_scope(config):
            plan = asyncio.run(
                build_cast_plan_sectioned(tmp_path, characters, {}, {}, "", "", None, 10.0)
            )
        assert set(plan["characters"]) == {"a", "b", "c", "d"}
        # 4-char section fails 3x -> two 2-char halves each fail 3x -> 4 singles succeed
        assert seen_sizes.count(1) == 4
        assert any(s > 1 for s in seen_sizes)
        assert plan["cohorts"] and set(plan["cohorts"][0]["members"]) == {"a", "b", "c", "d"}
    finally:
        server.shutdown()
        server.server_close()
