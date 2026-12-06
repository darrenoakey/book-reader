import json
import tempfile
import wave
from pathlib import Path

import pytest

from src.breeze_voices import (
    REFERENCE_TEXT,
    load_breeze_manifest,
    prepare_breeze_voices,
)


# ##################################################################
# write real wav
# write a real 0.2s 16 kHz mono silence wav (well over the 100 byte reuse threshold)
def _write_wav(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x00" * 3200)


def _write_voiced_wav(path: Path, hz: float = 210.0, seconds: float = 1.0, rate: int = 24000) -> None:
    import math
    import struct

    path.parent.mkdir(parents=True, exist_ok=True)
    samples = [int(14000 * math.sin(2.0 * math.pi * hz * i / rate)) for i in range(int(rate * seconds))]
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(struct.pack(f"<{len(samples)}h", *samples))


# ##################################################################
# test reference text
# the shared reference line is two sentences, short enough to clone well
def test_reference_text_is_short_two_sentences() -> None:
    assert REFERENCE_TEXT.count(".") == 2
    assert len(REFERENCE_TEXT.split()) < 25


# ##################################################################
# test load manifest absolutizes
# ref_wav paths become absolute under the output dir and other fields are untouched
def test_load_manifest_makes_ref_wav_absolute() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        (out / "breeze_voices.json").write_text(
            json.dumps(
                {
                    "ann": {
                        "ref_wav": "voices/ann.wav",
                        "ref_text": "hi",
                        "description": "d",
                    }
                }
            ),
            encoding="utf-8",
        )
        manifest = load_breeze_manifest(out)
        assert manifest["ann"]["ref_wav"] == str(out / "voices/ann.wav")
        assert manifest["ann"]["ref_text"] == "hi"


# ##################################################################
# test load manifest missing
# a missing manifest fails closed
def test_load_manifest_missing() -> None:
    with (
        tempfile.TemporaryDirectory() as tmp,
        pytest.raises(ValueError, match="breeze_voices.json not found"),
    ):
        load_breeze_manifest(Path(tmp))


# ##################################################################
# test prepare requires voices json
# preparation cannot start without character descriptions
def test_prepare_requires_voices_json() -> None:
    with (
        tempfile.TemporaryDirectory() as tmp,
        pytest.raises(ValueError, match="voices.json not found"),
    ):
        prepare_breeze_voices(Path(tmp))


# ##################################################################
# test prepare empty cast fails
# an empty cast yields no manifest entries and must not report success
def test_prepare_empty_cast_fails() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        (out / "voices.json").write_text("{}", encoding="utf-8")
        with pytest.raises(ValueError, match="no voices prepared"):
            prepare_breeze_voices(out)


# ##################################################################
# test prepare reuses finished voices
# characters that already have a manifest entry and a real wav are skipped with no synthesis, and the manifest is preserved
def test_prepare_reuses_finished_voices() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        (out / "voices.json").write_text(
            json.dumps({"ann": {"description": "bright"}, "bob": {"description": "gruff"}}),
            encoding="utf-8",
        )
        manifest = {
            cid: {
                "ref_wav": f"voices/{cid}.wav",
                "ref_text": REFERENCE_TEXT,
                "description": {"ann": "bright", "bob": "gruff"}[cid],
            }
            for cid in ("ann", "bob")
        }
        for cid in manifest:
            _write_wav(out / "voices" / f"{cid}.wav")
        (out / "breeze_voices.json").write_text(json.dumps(manifest), encoding="utf-8")
        path = prepare_breeze_voices(out)
        assert path == out / "breeze_voices.json"
        assert json.loads(path.read_text(encoding="utf-8")) == manifest
        loaded = load_breeze_manifest(out)
        assert Path(loaded["ann"]["ref_wav"]).exists()


# ##################################################################
# test design instructions deep tier
# a pitch-ceilinged profile gets verbatim attempts, then the calm
# low-register fallback, then a bounded deep low-register tier with fresh
# seeds; unbounded profiles keep the exact description on every attempt
def test_design_instructions_deep_low_register_tier() -> None:
    from src.breeze_voices import (
        DEEP_DESIGN_ATTEMPTS,
        DEEP_LOW_REGISTER_CUE,
        LOW_REGISTER_CUE,
        MAX_DESIGN_ATTEMPTS,
        VERBATIM_DESIGN_ATTEMPTS,
        design_instructions,
        design_seed,
    )

    desc = "Male, middle-aged. Rich, resonant voice with confident projection."
    profile = {"gender": "male", "age_band": "middle_aged", "vocal_size": "rich"}
    plan = design_instructions(desc, profile)
    assert plan[:VERBATIM_DESIGN_ATTEMPTS] == [desc] * VERBATIM_DESIGN_ATTEMPTS
    calm = plan[VERBATIM_DESIGN_ATTEMPTS:MAX_DESIGN_ATTEMPTS]
    assert calm and all(LOW_REGISTER_CUE in step for step in calm)
    deep = plan[MAX_DESIGN_ATTEMPTS:]
    assert len(deep) == DEEP_DESIGN_ATTEMPTS
    assert all(DEEP_LOW_REGISTER_CUE in step for step in deep)
    # every attempt is a distinct (instruction, seed) pair, so a resume
    # after the old six attempts generates genuinely new candidates
    pairs = {(step, design_seed(1000, i)) for i, step in enumerate(plan)}
    assert len(pairs) == len(plan)
    assert design_instructions(desc, None) == [desc] * MAX_DESIGN_ATTEMPTS


# ##################################################################
# test prepare active only skips unrelated missing voices
# an `only` filter never synthesizes or lists a described voice outside the active set
def test_prepare_only_skips_non_active_missing_voice() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        (out / "voices.json").write_text(
            json.dumps({"ann": {"description": "bright"}, "bob": {"description": "gruff"}}),
            encoding="utf-8",
        )
        manifest = {"ann": {"ref_wav": "voices/ann.wav", "ref_text": REFERENCE_TEXT, "description": "bright"}}
        _write_voiced_wav(out / "voices" / "ann.wav", hz=210.0)
        (out / "breeze_voices.json").write_text(json.dumps(manifest), encoding="utf-8")
        path = prepare_breeze_voices(out, only={"ann"})
        assert json.loads(path.read_text(encoding="utf-8")) == manifest
        assert not (out / "voices" / "bob.wav").exists()


# ##################################################################
# test breeze with pinned kokoro narrator
# a Breeze production with narrator_stock_voice.txt pins the narrator to that
# Kokoro voice without designing a narrator WAV, while characters still keep
# Breeze reference WAVs and audio binding hashes the pinned Kokoro narrator.
def test_breeze_pinned_kokoro_narrator_and_audio_binding(tmp_path: Path) -> None:
    import hashlib

    from src.cast_plan import SIDECAR_VOICES, plan_fingerprint, write_plan_sidecar
    from src.voice_assets import require_audio_binding, require_materialized_voices

    out = tmp_path / "proj"
    out.mkdir()
    (out / "narrator_stock_voice.txt").write_text("af_kore\n", encoding="utf-8")
    characters = {
        "narrator": {"name": "Narrator"},
        "ann": {"name": "Ann"},
    }
    (out / "characters.json").write_text(json.dumps(characters), encoding="utf-8")
    plan = {
        "fingerprint": plan_fingerprint(characters, {}, "", {}, {}),
        "story_context": "",
        "characters": {
            "narrator": {
                "gender": "unknown", "age_band": "unknown", "approx_age": None,
                "accent": "unknown", "vocal_size": "rich", "distinct_from": [],
                "accent_source": "individual", "evidence": [],
            },
            "ann": {
                "gender": "female", "age_band": "adult", "approx_age": "30s",
                "accent": "American English", "vocal_size": "medium", "distinct_from": [],
                "accent_source": "individual", "evidence": [],
            },
        },
        "cohorts": [],
    }
    (out / "cast_plan.json").write_text(json.dumps(plan), encoding="utf-8")
    voices = {
        "narrator": {"description": "A deep, grounded audiobook narrator with steady, understated neutral prosody."},
        "ann": {"description": "An adult female American English voice with a clear, steady tone."},
    }
    (out / "voices.json").write_text(json.dumps(voices), encoding="utf-8")
    write_plan_sidecar(out, plan["fingerprint"], SIDECAR_VOICES)

    _write_voiced_wav(out / "voices" / "ann.wav", hz=210.0)
    ann_sha = hashlib.sha256((out / "voices" / "ann.wav").read_bytes()).hexdigest()
    (out / "breeze_voices.json").write_text(
        json.dumps({
            "ann": {
                "ref_wav": "voices/ann.wav",
                "ref_text": REFERENCE_TEXT,
                "description": voices["ann"]["description"],
                "sha256": ann_sha,
            }
        }),
        encoding="utf-8",
    )

    path = prepare_breeze_voices(out)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    assert manifest["narrator"] == {
        "kokoro_voice": "af_kore",
        "speed": 1.0,
        "description": voices["narrator"]["description"],
    }
    assert not (out / "voices" / "narrator.wav").exists()

    loaded = load_breeze_manifest(out)
    assert loaded["narrator"]["kokoro_voice"] == "af_kore"
    assert Path(loaded["ann"]["ref_wav"]).is_file()

    require_materialized_voices(out, "breeze")
    audio_dir = out / "audio"
    require_audio_binding(out, audio_dir, "breeze")
    fp = json.loads((audio_dir / "voices_fingerprint.json").read_text(encoding="utf-8"))
    expected_narrator_fp = hashlib.sha256(
        json.dumps({"engine": "kokoro", "speed": 1.0, "voice": "af_kore"}, sort_keys=True).encode()
    ).hexdigest()
    assert fp["narrator"] == expected_narrator_fp

    # Changing the pin fails closed instead of silently reusing a different voice
    (out / "narrator_stock_voice.txt").write_text("bf_emma\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mismatched Kokoro narrator pin"):
        require_materialized_voices(out, "breeze")


# ##################################################################
# test symmetric female high-register design fallback
# floor-bounded female profiles try verbatim first, then strip contradictory
# low/hoarse delivery clauses and append HIGH_REGISTER_CUE.
def test_design_instructions_symmetric_female_floor_fallback() -> None:
    from src.breeze_voices import (
        HIGH_REGISTER_CUE,
        VERBATIM_DESIGN_ATTEMPTS,
        design_instructions,
    )

    desc = "Female, elderly speaker with a light vocal size. The voice is notably low-pitched and hoarse. Pace is slow."
    profile = {"gender": "female", "age_band": "older", "vocal_size": "light"}
    plan = design_instructions(desc, profile)
    assert plan[:VERBATIM_DESIGN_ATTEMPTS] == [desc] * VERBATIM_DESIGN_ATTEMPTS
    for fallback in plan[VERBATIM_DESIGN_ATTEMPTS:]:
        assert HIGH_REGISTER_CUE in fallback
        assert "low-pitched" not in fallback.lower()
        assert "hoarse" not in fallback.lower()
        assert "Pace is slow." in fallback
