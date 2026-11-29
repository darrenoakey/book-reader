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

import json
from pathlib import Path

# ~15 words with a natural intensity shift; short clips clone best.
REFERENCE_TEXT = "Listen to me. I have waited my whole life for this moment, and I am not giving up now."

# Fresh designs per character before a clip that keeps contradicting its
# profile's measured pitch fails the voices step instead of being used.
MAX_DESIGN_ATTEMPTS = 4
SEED_STRIDE = 7919


# ##################################################################
# design checked clip
# design until the measured pitch fits the profile; never keep a failing clip
def _design_checked(char_id: str, description: str, profile: dict | None, ref_wav: Path, seed: int) -> float | None:
    from src.arbiter_tts import tts_breeze_design_to_file
    from src.voice_pitch import pitch_violations

    rejected = []
    for attempt in range(MAX_DESIGN_ATTEMPTS):
        tts_breeze_design_to_file(
            description=description,
            text=REFERENCE_TEXT,
            output_path=ref_wav,
            seed=seed + attempt * SEED_STRIDE,
        )
        measured, problems = pitch_violations(ref_wav, profile)
        if not problems:
            return measured
        rejected.append(f"attempt {attempt + 1}: {'; '.join(problems)}")
        print(f"    {char_id}: rejected designed clip ({'; '.join(problems)})")
    ref_wav.unlink(missing_ok=True)
    raise ValueError(
        f"breeze voice design for {char_id} never matched its profile after {MAX_DESIGN_ATTEMPTS} attempts: "
        + " | ".join(rejected)
    )


# ##################################################################
# prepare breeze voices
# design one reference clip per character (or only the `only` ids); returns breeze_voices.json path
def prepare_breeze_voices(output_dir: Path, only: set[str] | None = None) -> Path:
    from src.voice_pitch import pitch_violations, profile_for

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

    for index, (char_id, info) in enumerate(sorted(descriptions.items())):
        if not isinstance(info, dict):
            continue  # defensive: non-character metadata keys are never designed
        if only is not None and char_id not in only:
            continue
        ref_wav = voices_dir / f"{char_id}.wav"
        description = (info or {}).get("description") or "A clear neutral voice."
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
            _, problems = pitch_violations(ref_wav, profile)
            if problems:
                # A materialized clip that speaks outside its profile (a design
                # that ignored its instruction, or a clip carried forward under
                # a new description) must never clone another line.
                raise ValueError(
                    f"breeze reference clip for {char_id} contradicts its profile: {'; '.join(problems)}. "
                    f"Archive voices/{char_id}.wav, its manifest entry and the rendered audio to redesign it."
                )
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
        measured = _design_checked(char_id, description, profile, ref_wav, 1000 + index)
        manifest[char_id] = {
            "ref_wav": str(ref_wav.relative_to(output_dir)),
            "ref_text": REFERENCE_TEXT,
            "description": description,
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
        info["ref_wav"] = str(output_dir / info["ref_wav"])
    return manifest
