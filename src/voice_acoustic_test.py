import asyncio
import json
import tempfile
from pathlib import Path

import pytest

from src.voice_acoustic import (
    SYSTEM_PROMPT,
    generate_acoustic_descriptions,
    generate_one,
)


# ##################################################################
# test system prompt rules
# the prompt carries the acoustic-only rules the voice-design model depends on
def test_system_prompt_rules() -> None:
    assert "ACOUSTIC" in SYSTEM_PROMPT
    assert "DO NOT include personality" in SYSTEM_PROMPT
    assert "No celebrity names" in SYSTEM_PROMPT


# ##################################################################
# test generate one unknown character
# asking for a character that is not in voices.json fails closed before any model call
def test_generate_one_unknown_character() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        (out / "voices.json").write_text(json.dumps({"ann": {"description": "bright"}}), encoding="utf-8")
        with pytest.raises(ValueError, match="ghost not in voices.json"):
            asyncio.run(generate_one(out, "ghost"))


# ##################################################################
# test generate descriptions missing file
# a missing voices.json is an error, not an empty result
def test_generate_descriptions_missing_file() -> None:
    with tempfile.TemporaryDirectory() as tmp, pytest.raises(FileNotFoundError):
        asyncio.run(generate_acoustic_descriptions(Path(tmp)))


# ##################################################################
# test generate descriptions empty cast
# an empty cast makes no model calls and leaves voices.json an empty object
def test_generate_descriptions_empty_cast() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        (out / "voices.json").write_text("{}", encoding="utf-8")
        assert asyncio.run(generate_acoustic_descriptions(out)) == {}
        assert json.loads((out / "voices.json").read_text(encoding="utf-8")) == {}


def test_musical_delivery_guard_and_spoken_mode():
    from src.voice_acoustic import (
        description_violations,
        musical_delivery_terms,
        self_description,
    )

    menolly = (
        "Female, early teens, British Colonial accent. Light vocal size with a clear, strong, true tone. "
        "Pace varies: hesitant and defensive when challenged, but fluid and musical when discussing or singing about music. "
        "Distinctive traits include a half-teasing, half-annoyed edge, occasional tightness from over-singing, "
        "and a youthful, lanky energy."
    )
    assert description_violations(menolly, {})
    assert "over-singing" in musical_delivery_terms(self_description(menolly))
    assert self_description("Pace varies: hesitant and defensive when challenged, but fluid and musical when discussing or singing about music.") == (
        "Pace varies: hesitant and defensive when challenged."
    )
    assert not musical_delivery_terms("A subtle coastal lilt, with a slow deliberate cadence and clipped rhythm.")
    for term in ("melodic", "over-singing", "singsong", "lilting"):
        assert musical_delivery_terms(term)
    assert self_description("A warm voice, distinctiveness from other characters.") == "A warm voice."


def test_strip_musical_delivery_keeps_spoken_qualitites():
    from src.voice_acoustic import description_violations, strip_musical_delivery

    stripped = strip_musical_delivery(
        "A woman in her thirties with a warm, melodic voice and a subtle vibrato, steady pace."
    )
    assert "melodic" not in stripped and "vibrato" not in stripped
    assert "thirties" in stripped and "warm" in stripped
    assert not description_violations(stripped, {"gender": "female", "age_band": "adult"})
