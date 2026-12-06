import json
import wave
from pathlib import Path

import numpy as np
import pytest

from src import narrator_voice
from src.breeze_voices import REFERENCE_TEXT, prepare_breeze_voices
from src.cast_plan import SIDECAR_VOICES, plan_fingerprint, write_plan_sidecar
from src.narrator_voice import DEEP_MALE, FEMALE, NEUTRAL
from src.narrator_voice import description as narrator_description
from src.voice_assets import remember_reference, require_materialized_voices
from src.voice_pitch import (
    expected_bounds,
    median_f0,
    narrator_profile,
    pitch_violations,
    profile_for,
)

RICH_MALE = {"gender": "male", "age_band": "middle_aged", "vocal_size": "rich"}
ADULT_FEMALE = {"gender": "female", "age_band": "adult", "vocal_size": "medium"}
MALE_DESCRIPTION = "Male, middle-aged, British English accent, a rich low baritone with a warm chest tone."
LOUD_DESCRIPTION = (
    "Male, middle-aged, British English accent, a rich low baritone with a heavy timbre. "
    "Loud, booming delivery that dominates the room. Gruff yet hearty."
)


# ##################################################################
# voiced wav
# a real harmonic-rich voiced signal at a known f0 with syllable-like gaps,
# written as 16 kHz PCM so the measurement decodes it exactly as a clip
def voiced_wav(path: Path, f0: float, seconds: float = 3.0, rate: int = 16000) -> Path:
    t = np.arange(int(seconds * rate)) / rate
    wobble = 1.0 + 0.02 * np.sin(2 * np.pi * 3.0 * t)
    phase = 2 * np.pi * np.cumsum(f0 * wobble) / rate
    signal = sum((0.6**k) * np.sin(k * phase) for k in range(1, 9))
    envelope = (np.sin(2 * np.pi * 2.0 * t) > -0.3).astype(float)
    samples = (signal * envelope / np.max(np.abs(signal)) * 0.5 * 32767).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(samples.tobytes())
    return path


def silent_wav(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(b"\x00\x00" * 16000)
    return path


@pytest.mark.parametrize("f0", [100.0, 140.0, 210.0, 260.0])
def test_median_f0_measures_known_pitch(tmp_path: Path, f0: float) -> None:
    measured = median_f0(voiced_wav(tmp_path / "v.wav", f0))
    assert measured is not None
    assert abs(measured / f0 - 1) < 0.04


def test_silence_has_no_pitch(tmp_path: Path) -> None:
    assert median_f0(silent_wav(tmp_path / "s.wav")) is None


def test_only_adult_gendered_profiles_are_bounded() -> None:
    assert expected_bounds(RICH_MALE) == (None, 160.0)
    assert expected_bounds(ADULT_FEMALE) == (160.0, None)
    assert expected_bounds({"gender": "male", "age_band": "teen", "vocal_size": "light"}) is None
    assert expected_bounds({"gender": "unknown", "age_band": "adult", "vocal_size": "rich"}) is None
    assert expected_bounds(None) is None


def test_high_clip_violates_rich_male_profile(tmp_path: Path) -> None:
    measured, problems = pitch_violations(voiced_wav(tmp_path / "v.wav", 215.0), RICH_MALE)
    assert measured is not None and measured > 160
    assert problems and "ceiling" in problems[0]
    _, ok = pitch_violations(voiced_wav(tmp_path / "low.wav", 110.0), RICH_MALE)
    assert ok == []


def test_low_clip_violates_adult_female_profile(tmp_path: Path) -> None:
    _, problems = pitch_violations(voiced_wav(tmp_path / "v.wav", 120.0), ADULT_FEMALE)
    assert problems and "floor" in problems[0]
    _, ok = pitch_violations(voiced_wav(tmp_path / "ok.wav", 220.0), ADULT_FEMALE)
    assert ok == []


def test_silent_clip_for_bounded_profile_is_a_violation(tmp_path: Path) -> None:
    measured, problems = pitch_violations(silent_wav(tmp_path / "s.wav"), RICH_MALE)
    assert measured is None
    assert problems and "no voiced speech" in problems[0]


def test_unbounded_profile_skips_measurement(tmp_path: Path) -> None:
    assert pitch_violations(silent_wav(tmp_path / "s.wav"), {"gender": "female", "age_band": "teen"}) == (None, [])


def test_narrator_profile_follows_configured_template_only(tmp_path: Path) -> None:
    config = tmp_path / "config.toml"
    project = tmp_path / "book"
    project.mkdir()
    # the default is now the gender-free newsreader, which has no pitch bound
    config.write_text("")
    assert narrator_profile(project, narrator_description(narrator_voice.NEWSREADER), config) is None
    # an explicit deep male choice still carries its bounded profile
    config.write_text('[audiobook]\nnarrator_voice = "deep male"\n')
    assert narrator_profile(project, narrator_description(DEEP_MALE), config) == {
        "gender": "male",
        "age_band": "adult",
        "vocal_size": "rich",
    }
    assert narrator_profile(project, "A medium-sized British English voice.", config) is None
    config.write_text('[audiobook]\nnarrator_voice = "female"\n')
    assert narrator_profile(project, narrator_description(FEMALE), config)["gender"] == "female"
    assert narrator_profile(project, narrator_description(NEUTRAL), config) is None
    assert profile_for(project, "groghe", MALE_DESCRIPTION, {"characters": {"groghe": RICH_MALE}}) == RICH_MALE


# ##################################################################
# planned project
# a typed casting plan with one adult rich male and his materialized clip
def planned_project(path: Path, clip_f0: float, description: str = MALE_DESCRIPTION) -> Path:
    characters = {"groghe": {"name": "Groghe", "bio": "A heavy-set Lord Holder."}}
    profile = {**RICH_MALE, "accent": "British English", "approx_age": "50", "distinct_from": [], "evidence": []}
    plan = {"fingerprint": plan_fingerprint(characters, {}), "characters": {"groghe": profile}, "cohorts": []}
    path.mkdir(parents=True, exist_ok=True)
    (path / "characters.json").write_text(json.dumps(characters))
    (path / "cast_plan.json").write_text(json.dumps(plan))
    (path / "voices.json").write_text(json.dumps({"groghe": {"description": description}}))
    write_plan_sidecar(path, plan["fingerprint"], SIDECAR_VOICES)
    voiced_wav(path / "voices" / "groghe.wav", clip_f0)
    remember_reference(path, "breeze", "groghe", description)
    manifest = json.loads((path / "breeze_voices.json").read_text())
    manifest["groghe"]["ref_text"] = REFERENCE_TEXT
    (path / "breeze_voices.json").write_text(json.dumps(manifest))
    return path


def test_prepare_refuses_materialized_clip_that_contradicts_profile(tmp_path: Path) -> None:
    project = planned_project(tmp_path / "book", 215.0)
    with pytest.raises(ValueError, match="groghe contradicts its profile"):
        prepare_breeze_voices(project)


def test_prepare_keeps_materialized_clip_that_fits_profile(tmp_path: Path) -> None:
    project = planned_project(tmp_path / "book", 110.0)
    before = (project / "breeze_voices.json").read_text()
    prepare_breeze_voices(project)
    assert (project / "breeze_voices.json").read_text() == before


# ##################################################################
# test resumed render refuses a wrong clip
# a completed voices step is no excuse: every render re-checks each clip it
# will clone before a single line is synthesized
def test_materialized_voices_refuse_clip_that_contradicts_profile(tmp_path: Path) -> None:
    project = planned_project(tmp_path / "book", 215.0)
    with pytest.raises(ValueError, match="groghe contradicts its profile.*clone step"):
        require_materialized_voices(project, "breeze")
    require_materialized_voices(planned_project(tmp_path / "ok", 110.0), "breeze")


# ##################################################################
# unprepared project
# the same rich-male plan with no clip or manifest entry yet, so the voices
# step must design one; attempts are pre-placed as real clips at their
# content-addressed paths, which the design call reuses without the network
def unprepared_project(path: Path, description: str = MALE_DESCRIPTION) -> Path:
    project = planned_project(path, 110.0, description)
    (project / "voices" / "groghe.wav").unlink()
    (project / "breeze_voices.json").unlink()
    return project


def attempt_clip(project: Path, attempt: int, f0: float, instruction: str = MALE_DESCRIPTION) -> Path:
    from src.breeze_voices import design_attempt_path, design_seed

    return voiced_wav(design_attempt_path(project, "groghe", instruction, design_seed(1000, attempt)), f0)


def test_design_retry_tries_a_new_seed_after_a_rejected_clip(tmp_path: Path) -> None:
    project = unprepared_project(tmp_path / "book")
    rejected = attempt_clip(project, 0, 215.0)
    accepted_bytes = attempt_clip(project, 1, 110.0).read_bytes()
    manifest = json.loads(prepare_breeze_voices(project).read_text())
    assert (project / "voices" / "groghe.wav").read_bytes() == accepted_bytes
    assert abs(manifest["groghe"]["median_f0_hz"] - 110.0) < 5
    assert manifest["groghe"]["description"] == MALE_DESCRIPTION
    assert rejected.is_file()
    require_materialized_voices(project, "breeze")


def test_design_fails_closed_when_every_seed_contradicts_profile(tmp_path: Path) -> None:
    from src.breeze_voices import design_instructions

    project = unprepared_project(tmp_path / "book")
    for attempt, instruction in enumerate(design_instructions(MALE_DESCRIPTION, RICH_MALE)):
        attempt_clip(project, attempt, 200.0 + attempt * 5, instruction)
    with pytest.raises(ValueError, match=f"never matched its profile after {len(design_instructions(MALE_DESCRIPTION, RICH_MALE))} attempts"):
        prepare_breeze_voices(project)
    assert not (project / "voices" / "groghe.wav").exists()
    assert not (project / "breeze_voices.json").exists()


def test_design_instructions_fall_back_to_calm_low_register_for_adult_males() -> None:
    from src.breeze_voices import (
        DEEP_LOW_REGISTER_CUE,
        HIGH_REGISTER_CUE,
        LOW_REGISTER_CUE,
        MAX_DESIGN_ATTEMPTS,
        VERBATIM_DESIGN_ATTEMPTS,
        design_instructions,
    )
    from src.voice_acoustic import (
        loud_delivery_terms,
        strip_loud_delivery,
        strip_low_delivery,
    )

    calm = strip_loud_delivery(LOUD_DESCRIPTION)
    assert not loud_delivery_terms(calm)
    assert "rich low baritone" in calm and "British English" in calm and "Gruff yet hearty" in calm
    plan = design_instructions(LOUD_DESCRIPTION, RICH_MALE)
    assert len(plan) > MAX_DESIGN_ATTEMPTS
    assert plan[:VERBATIM_DESIGN_ATTEMPTS] == [LOUD_DESCRIPTION] * VERBATIM_DESIGN_ATTEMPTS
    assert set(plan[VERBATIM_DESIGN_ATTEMPTS:MAX_DESIGN_ATTEMPTS]) == {f"{calm} {LOW_REGISTER_CUE}"}
    assert all(DEEP_LOW_REGISTER_CUE in step for step in plan[MAX_DESIGN_ATTEMPTS:])
    # a calm description still gets the low-register cue: calm wording alone measured too high
    quiet = design_instructions(MALE_DESCRIPTION, RICH_MALE)
    assert quiet[:VERBATIM_DESIGN_ATTEMPTS] == [MALE_DESCRIPTION] * VERBATIM_DESIGN_ATTEMPTS
    assert set(quiet[VERBATIM_DESIGN_ATTEMPTS:MAX_DESIGN_ATTEMPTS]) == {f"{MALE_DESCRIPTION} {LOW_REGISTER_CUE}"}
    assert all(DEEP_LOW_REGISTER_CUE in step for step in quiet[MAX_DESIGN_ATTEMPTS:])
    teen = {"gender": "male", "age_band": "teen", "vocal_size": "light"}
    assert design_instructions(LOUD_DESCRIPTION, teen) == [LOUD_DESCRIPTION] * MAX_DESIGN_ATTEMPTS
    female_plan = design_instructions(LOUD_DESCRIPTION, ADULT_FEMALE)
    assert female_plan[:VERBATIM_DESIGN_ATTEMPTS] == [LOUD_DESCRIPTION] * VERBATIM_DESIGN_ATTEMPTS
    assert set(female_plan[VERBATIM_DESIGN_ATTEMPTS:]) == {f"{strip_low_delivery(LOUD_DESCRIPTION)} {HIGH_REGISTER_CUE}"}


def test_loud_design_rejected_for_pitch_is_redesigned_with_calm_instruction(tmp_path: Path) -> None:
    from src.breeze_voices import LOW_REGISTER_CUE, VERBATIM_DESIGN_ATTEMPTS
    from src.voice_acoustic import strip_loud_delivery

    project = unprepared_project(tmp_path / "book", LOUD_DESCRIPTION)
    for attempt in range(VERBATIM_DESIGN_ATTEMPTS):
        attempt_clip(project, attempt, 215.0, LOUD_DESCRIPTION)
    fallback = f"{strip_loud_delivery(LOUD_DESCRIPTION)} {LOW_REGISTER_CUE}"
    accepted = attempt_clip(project, VERBATIM_DESIGN_ATTEMPTS, 115.0, fallback).read_bytes()
    manifest = json.loads(prepare_breeze_voices(project).read_text())
    assert (project / "voices" / "groghe.wav").read_bytes() == accepted
    assert manifest["groghe"]["description"] == LOUD_DESCRIPTION
    assert manifest["groghe"]["design_instruction"] == fallback
    require_materialized_voices(project, "breeze")
