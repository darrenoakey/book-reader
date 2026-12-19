import asyncio
import json
import tempfile
from pathlib import Path

import pytest

from src.voice_description import _validated_description, generate_voices_sync

RECORDINGS = Path(__file__).parent / "testdata" / "casting-recordings"


# ##################################################################
# test bounded repair carries exact age cue
# a missing middle_aged cue must be named in the single repair request and the
# result still has to pass deterministic validation; invalid output fails closed.
def test_bounded_description_repairs_middle_aged_age_cue(monkeypatch) -> None:
    prompts = []

    async def answer(prompt: str, root=None) -> str:
        prompts.append(prompt)
        if len(prompts) == 1:
            return "A male British voice with a deep, steady delivery."
        return "A middle-aged male British voice with a deep, steady delivery."

    monkeypatch.setattr("src.voice_description.query_sonnet", answer)
    plan = {
        "characters": {
            "master_oldive": {
                "gender": "male",
                "age_band": "middle_aged",
                "accent": "British English (Southern English)",
                "vocal_size": "medium",
            }
        }
    }
    text = asyncio.run(
        _validated_description("master_oldive", "Design the voice.", plan, None)
    )
    assert "middle-aged" in text
    assert len(prompts) == 2
    assert "middle_aged" in prompts[1]


# ##################################################################
# test each repair attempt is a fresh question
# The answer cache is keyed on the prompt. A contradicting description whose
# only repair prompt was fixed would replay the same failing pair on every
# resume forever (Skies: bargen, high/thin against a text-evidenced baritone).
# Every attempt's prompt must differ, so a resume genuinely re-asks.
def test_each_repair_attempt_is_a_distinct_prompt(monkeypatch) -> None:
    prompts = []

    async def answer(prompt: str, root=None) -> str:
        prompts.append(prompt)
        return "A high, thin voice with melodic delivery."  # never satisfies a rich low baritone

    monkeypatch.setattr("src.voice_description.query_sonnet", answer)
    plan = {
        "characters": {
            "bargen": {
                "gender": "male",
                "age_band": "older",
                "accent": "unknown",
                "vocal_size": "rich",
                "stated_voice": [
                    {"aspect": "quality", "fact": "raising his harsh baritone voice"}
                ],
            }
        }
    }
    try:
        asyncio.run(_validated_description("bargen", "Design the voice.", plan, None))
    except ValueError as error:
        assert "after 3 repair attempts" in str(error)
    else:
        raise AssertionError("a persistent contradiction must fail closed")
    # the original ask plus exactly DESCRIPTION_REPAIR_MAX_ATTEMPTS distinct repairs
    from src.voice_description import DESCRIPTION_REPAIR_MAX_ATTEMPTS

    assert len(prompts) == 1 + DESCRIPTION_REPAIR_MAX_ATTEMPTS
    assert len(set(prompts)) == len(prompts), (
        "every attempt must be a fresh, differently-keyed question"
    )
    assert "attempt 1 of" in prompts[1] and "attempt 3 of" in prompts[3]


# ##################################################################
# test a contradiction that clears on a later attempt is accepted
# the whole point of the loop: the second or third fresh ask may satisfy the plan
def test_repair_succeeds_on_a_later_attempt(monkeypatch) -> None:
    prompts = []

    async def answer(prompt: str, root=None) -> str:
        prompts.append(prompt)
        if len(prompts) < 3:
            return "A high, thin voice with melodic delivery."
        return "An older man with a rich, low, harsh baritone; plain conversational speech."

    monkeypatch.setattr("src.voice_description.query_sonnet", answer)
    plan = {
        "characters": {
            "bargen": {
                "gender": "male",
                "age_band": "older",
                "accent": "unknown",
                "vocal_size": "rich",
                "stated_voice": [
                    {"aspect": "quality", "fact": "raising his harsh baritone voice"}
                ],
            }
        }
    }
    text = asyncio.run(
        _validated_description("bargen", "Design the voice.", plan, None)
    )
    assert "baritone" in text and len(prompts) == 3


# ##################################################################
# test the validator is never weakened by the loop
# a gender contradiction is still fatal; the loop only re-asks, it never accepts
def test_repair_loop_never_accepts_a_gender_contradiction(monkeypatch) -> None:
    prompts = []

    async def answer(prompt: str, root=None) -> str:
        prompts.append(prompt)
        return "A woman in her thirties with a bright, ringing soprano."

    monkeypatch.setattr("src.voice_description.query_sonnet", answer)
    plan = {
        "characters": {
            "bargen": {
                "gender": "male",
                "age_band": "older",
                "accent": "unknown",
                "vocal_size": "rich",
            }
        }
    }
    with pytest.raises(
        ValueError, match="contradicts the cast plan after 3 repair attempts"
    ):
        asyncio.run(_validated_description("bargen", "Design the voice.", plan, None))


# ##################################################################
# test generate voices real
# calls claude haiku to generate voice descriptions
def test_generate_voices_real() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        output_dir = tmpdir / "output"
        output_dir.mkdir(parents=True)
        characters = {
            "john": {
                "name": "John",
                "bio": "A tall man in his forties with dark hair. Speaks slowly and thoughtfully.",
            },
            "narrator": {
                "name": "Narrator",
                "bio": "An authoritative but warm narrator for a family drama novel.",
            },
        }
        characters_path = output_dir / "characters.json"
        characters_path.write_text(json.dumps(characters), encoding="utf-8")
        result_path = generate_voices_sync(output_dir, cache_root=RECORDINGS)
        assert result_path.exists()
        voices = json.loads(result_path.read_text())
        assert "john" in voices
        assert "narrator" in voices
        assert "description" in voices["john"]
        assert "description" in voices["narrator"]
        assert len(voices["john"]["description"]) > 20
        assert len(voices["narrator"]["description"]) > 20


# ##################################################################
# test generate voices idempotent
# verify a genuinely fresh, plan-bound voices.json is not overwritten
def test_generate_voices_idempotent() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        output_dir = tmpdir / "output"
        output_dir.mkdir(parents=True)
        characters = {"test": {"name": "Test", "bio": "Test character"}}
        characters_path = output_dir / "characters.json"
        characters_path.write_text(json.dumps(characters), encoding="utf-8")
        voices_path = generate_voices_sync(output_dir, cache_root=RECORDINGS)
        before = voices_path.read_bytes()
        modified = voices_path.stat().st_mtime_ns
        generate_voices_sync(output_dir, cache_root=RECORDINGS)
        assert voices_path.read_bytes() == before
        assert voices_path.stat().st_mtime_ns == modified
        assert set(json.loads(before)) == set(characters)
