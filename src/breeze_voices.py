"""Per-character Breeze TTS voice preparation.

Breeze TTS 2 has no fixed speaker bank: it creates a voice from a
natural-language description (voice design) and can then clone that voice
from a short reference clip (voice clone / direction). To keep a character's
timbre stable across hundreds of lines we:

  1. voice-DESIGN one short reference clip per character (instruction = the
     character's voice description from voices.json, cfg_scale 4 for strong
     instruction-following),
  2. save it as ``voices/<char_id>.wav`` with its exact transcript,
  3. record both in ``breeze_voices.json`` so the audio step can clone from
     the clip for every line the character speaks.

The reference text is fixed and deliberately emotional — two sentences with a
shift in intensity — so the clip demonstrates range the clone mode can draw
on. Every character reads the same words; only the voice differs.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

# ~15 words with a natural intensity shift; short clips clone best.
REFERENCE_TEXT = "Listen to me. I have waited my whole life for this moment, and I am not giving up now."

# Fresh designs per character before a clip that keeps contradicting its
# profile's measured pitch fails the voices step instead of being used.
MAX_DESIGN_ATTEMPTS = 6
# Attempts made with the exact description before falling back to the same
# description without its loud-delivery clauses (see design_instructions).
VERBATIM_DESIGN_ATTEMPTS = 2
SEED_STRIDE = 7919


# ##################################################################
# design instructions
# the instruction for each design attempt. Measured on real Breeze designs, a
# rich adult male described as "booming, theatrical" spoke at 200-260 Hz on
# every seed, and even a calm "rich, warm" description reached 178-201 Hz.
# Dropping loud-delivery clauses and stating a low chest register brought the
# same characters to 115-142 Hz. So once the verbatim attempts are rejected, a
# pitch-ceilinged (adult male) profile is redesigned from that calmed, low-cued
# instruction. Other profiles keep their exact description on every attempt.
LOW_REGISTER_CUE = "Speaking voice low-pitched, in the chest register."
HIGH_REGISTER_CUE = "Speaking voice clear and bright, in a higher feminine register."

# Final tier for a pitch-ceilinged profile whose calmed attempts still land
# just above the ceiling (measured: 171, 165, 164, 161 Hz against 160 Hz):
# a stronger low-register cue with fresh seeds. The ceiling itself is
# unchanged — a clip is still only ever accepted by pitch_violations.
DEEP_LOW_REGISTER_CUE = (
    "Speaking voice very low-pitched, deep in the chest register, relaxed, soft and unhurried."
)
DEEP_DESIGN_ATTEMPTS = 4


def design_instructions(description: str, profile: dict | None) -> list[str]:
    from src.voice_acoustic import strip_loud_delivery, strip_low_delivery
    from src.voice_pitch import expected_bounds

    bounds = expected_bounds(profile)
    if bounds is None:
        return [description] * MAX_DESIGN_ATTEMPTS
    if bounds[1] is not None:
        calmed = (strip_loud_delivery(description) or description).strip()
        fallback = f"{calmed} {LOW_REGISTER_CUE}"
        deep = f"{calmed} {DEEP_LOW_REGISTER_CUE}"
        return (
            [description] * VERBATIM_DESIGN_ATTEMPTS
            + [fallback] * (MAX_DESIGN_ATTEMPTS - VERBATIM_DESIGN_ATTEMPTS)
            + [deep] * DEEP_DESIGN_ATTEMPTS
        )
    if bounds[0] is not None:
        lifted = (strip_low_delivery(description) or description).strip()
        fallback = f"{lifted} {HIGH_REGISTER_CUE}"
        return [description] * VERBATIM_DESIGN_ATTEMPTS + [fallback] * (MAX_DESIGN_ATTEMPTS - VERBATIM_DESIGN_ATTEMPTS)
    return [description] * MAX_DESIGN_ATTEMPTS


# ##################################################################
# design attempt path
# each attempt is its own content-addressed file (character, exact description,
# seed): the design call reuses any existing output, so sharing one path would
# re-measure the first clip instead of trying a new seed, and a finished attempt
# can only ever be reused for the identical inputs.
def design_attempt_path(output_dir: Path, char_id: str, description: str, seed: int) -> Path:
    key = hashlib.sha256(json.dumps([char_id, description, seed, REFERENCE_TEXT]).encode("utf-8")).hexdigest()[:16]
    return output_dir / "voices" / ".design" / f"{char_id}-{key}.wav"


def design_seed(base_seed: int, attempt: int) -> int:
    return base_seed + attempt * SEED_STRIDE


# ##################################################################
# design checked clip
# design until the measured pitch fits the profile; never keep a failing clip
def _design_checked(
    output_dir: Path, char_id: str, description: str, profile: dict | None, ref_wav: Path, seed: int
) -> tuple[float | None, str]:
    """Returns (measured median f0, the instruction that produced the accepted clip)."""
    from src.arbiter_tts import tts_breeze_design_to_file
    from src.voice_pitch import pitch_violations

    rejected = []
    for attempt, instruction in enumerate(design_instructions(description, profile)):
        candidate = design_attempt_path(output_dir, char_id, instruction, design_seed(seed, attempt))
        candidate.parent.mkdir(parents=True, exist_ok=True)
        tts_breeze_design_to_file(
            description=instruction,
            text=REFERENCE_TEXT,
            output_path=candidate,
            seed=design_seed(seed, attempt),
        )
        measured, problems = pitch_violations(candidate, profile)
        if not problems:
            ref_wav.parent.mkdir(parents=True, exist_ok=True)
            candidate.replace(ref_wav)
            return measured, instruction
        if instruction == description:
            variant = ""
        elif DEEP_LOW_REGISTER_CUE in instruction:
            variant = " (deep low-register fallback)"
        else:
            variant = " (calm low-register fallback)"
        rejected.append(f"attempt {attempt + 1}{variant}: {'; '.join(problems)}")
        print(f"    {char_id}: rejected designed clip{variant} ({'; '.join(problems)})")
    ref_wav.unlink(missing_ok=True)
    instructions = design_instructions(description, profile)
    raise ValueError(
        f"breeze voice design for {char_id} never matched its profile after {len(instructions)} attempts: "
        + " | ".join(rejected)
    )


# ##################################################################
# prepare breeze voices
# design one reference clip per character (or only the `only` ids); returns breeze_voices.json path
def prepare_breeze_voices(output_dir: Path, only: set[str] | None = None) -> Path:
    from src.narrator_stock import require_narrator_route
    from src.voice_assets import require_profile_pitch
    from src.voice_pitch import pitch_violations, profile_for

    # Before a single clip is designed: a deployment that declared a Kokoro stock
    # narrator must not have that narrator silently cloned by Breeze. Weyrs was
    # narrated on Breeze for 6+ hours because this check did not exist.
    require_narrator_route(output_dir, "breeze")
    voices_json = output_dir / "voices.json"
    if not voices_json.exists():
        raise ValueError("voices.json not found — run the voices_desc step first")
    descriptions = json.loads(voices_json.read_text(encoding="utf-8"))
    from src.voice_assets import require_current_descriptions

    plan = require_current_descriptions(output_dir)

    voices_dir = output_dir / "voices"
    voices_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "breeze_voices.json"
    manifest: dict = {}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    from src.kokoro_voices import narrator_stock_voice

    pinned_narrator = narrator_stock_voice(output_dir)

    for index, (char_id, info) in enumerate(sorted(descriptions.items())):
        if not isinstance(info, dict):
            continue  # defensive: non-character metadata keys are never designed
        if only is not None and char_id not in only:
            continue
        description = (info or {}).get("description") or "A clear neutral voice."
        if char_id == "narrator" and pinned_narrator is not None:
            manifest[char_id] = {
                "kokoro_voice": pinned_narrator,
                "speed": 1.0,
                "description": description,
            }
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            print(f"  breeze voice {index + 1}/{len(descriptions)}: narrator (pinned Kokoro {pinned_narrator})")
            continue
        ref_wav = voices_dir / f"{char_id}.wav"
        profile = profile_for(output_dir, char_id, description, plan)
        if char_id in manifest and ref_wav.exists() and ref_wav.stat().st_size >= 100:
            existing = manifest[char_id]
            if existing.get("description") != description:
                # A materialized clip whose description changed (new cast plan,
                # new profile) must never be silently reused for cloning — it
                # would keep the OLD gender/accent. Fail closed with an explicit
                # archive/recast instruction instead.
                raise ValueError(
                    f"breeze reference clip for {char_id} was designed for a different "
                    f"description; refusing to reuse a stale clip. Archive the old clip "
                    f"(voices/{char_id}.wav) and its rendered audio, or delete the "
                    f"manifest entry to recast: old={existing.get('description')!r} "
                    f"new={description!r}"
                )
            # a materialized clip that speaks outside its profile must never clone another line
            require_profile_pitch(output_dir, char_id, description, plan)
            continue
        from src.series_voices import copy_parent_reference

        inherited = copy_parent_reference(output_dir, char_id, description)
        if inherited is not None:
            measured, problems = pitch_violations(ref_wav, profile)
            if not problems:
                print(f"  breeze voice {index + 1}/{len(descriptions)}: {char_id} (series voice reused)")
                manifest[char_id] = {**inherited, **({"median_f0_hz": round(measured, 1)} if measured else {})}
                manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
                continue
            # the earlier book's clip is wrong for this profile; design afresh
            print(f"    {char_id}: series clip rejected ({'; '.join(problems)}); designing fresh")
            ref_wav.unlink(missing_ok=True)
        print(f"  breeze voice {index + 1}/{len(descriptions)}: {char_id}")
        measured, instruction = _design_checked(output_dir, char_id, description, profile, ref_wav, 1000 + index)
        manifest[char_id] = {
            "ref_wav": str(ref_wav.relative_to(output_dir)),
            "ref_text": REFERENCE_TEXT,
            # the casting contract stays the full description; a fallback
            # instruction is recorded as provenance of the accepted clip
            "description": description,
            **({"design_instruction": instruction} if instruction != description else {}),
            **({"median_f0_hz": round(measured, 1)} if measured else {}),
        }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if not manifest:
        raise ValueError("no voices prepared")
    return manifest_path


# ##################################################################
# load breeze manifest
# char_id -> {ref_wav (absolute), ref_text, description}
def load_breeze_manifest(output_dir: Path) -> dict:
    manifest_path = output_dir / "breeze_voices.json"
    if not manifest_path.exists():
        raise ValueError("breeze_voices.json not found — run the voices step first")
    from src.voice_assets import require_materialized_voices

    require_materialized_voices(output_dir, "breeze")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for info in manifest.values():
        if "ref_wav" in info:
            info["ref_wav"] = str(output_dir / info["ref_wav"])
    return manifest
