import asyncio
import json
from pathlib import Path

from src.cast_plan import (
    SIDECAR_VOICES,
    artifact_matches_plan,
    build_cast_plan,
    load_plan,
    plan_is_stale,
    plan_missing_characters,
    profile_block,
    read_plan_sidecar,
    write_plan_sidecar,
)
from src.casting_llm import ask_cached_async
from src.voice_acoustic import description_violations, self_description


# ##################################################################
# query sonnet
# voice-description generation via boringstack qwen3.6 (kept the name for
# call-site compatibility — it is no longer Sonnet)
async def query_sonnet(prompt: str, cache_root: Path | str | None = None) -> str:
    return (await ask_cached_async(prompt, root=cache_root)).strip()


# ##################################################################
# parse json response
# extract json from claude response handling markdown code blocks
def parse_json_response(text: str) -> dict:
    text = text.strip()
    if "```" in text:
        start = text.find("```")
        end = text.rfind("```")
        if start != end:
            block = text[start : end + 3]
            lines = block.split("\n")
            lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            text = "\n".join(lines)
    if not text.startswith("{"):
        brace_pos = text.find("{")
        if brace_pos != -1:
            text = text[brace_pos:]
            end_brace = text.rfind("}")
            if end_brace != -1:
                text = text[: end_brace + 1]
    return json.loads(text)


# ##################################################################
# ensure cast plan
# a fresh plan is built for a new project; a stale fingerprint (changed
# characters/source context) regenerates it BEFORE any description call so no
# description is ever produced against — or silently reused from — an old plan.
async def ensure_cast_plan(output_dir: Path, characters: dict, cache_root: Path | str | None = None) -> dict:
    missing = plan_missing_characters(output_dir, characters)
    if plan_is_stale(output_dir, characters) or missing:
        return await build_cast_plan(output_dir, characters, cache_root=cache_root)
    return load_plan(output_dir)


# ##################################################################
# plan constraints block
# the persisted whole-cast plan row for this character: gender, age band,
# accent (cohort-coherent), vocal size and distinctness are constraints the
# description MUST satisfy, so parallel calls cannot drift apart.
def _constraint_text(plan: dict, char_id: str) -> str:
    block = profile_block(plan, char_id)
    if not block:
        return "No cast-plan profile exists for this character; do not invent demographic details."
    return block


# ##################################################################
# bounded deterministic description repair
# the SAME boundary every engine's materialized descriptors pass through:
# known gender/age/accent from the plan must survive the description text,
# with ONE bounded model re-ask; a still-contradicting description fails
# closed (better no clip than a wrong-gender one).
# How many model re-asks a contradicting description gets before the step fails
# closed. The answer cache is keyed on the prompt, so a single repair whose
# prompt is fixed would replay the same failing pair on every resume forever;
# each attempt's prompt names the attempt, which makes it a fresh question.
DESCRIPTION_REPAIR_MAX_ATTEMPTS = 3


async def _validated_description(char_id: str, prompt: str, plan: dict | None, cache_root: Path | str | None) -> str:
    profile = (plan or {}).get("characters", {}).get(char_id) or {}
    text = self_description(await query_sonnet(prompt, cache_root))
    violations = description_violations(text, profile)
    if not violations:
        return text
    print(f"  {char_id}: description contradicts cast plan ({'; '.join(violations)}) — one bounded repair")
    for attempt in range(1, DESCRIPTION_REPAIR_MAX_ATTEMPTS + 1):
        repair = (
            prompt
            + f"\n\nYour previous reply was (attempt {attempt} of {DESCRIPTION_REPAIR_MAX_ATTEMPTS}):\n"
            + text
            + "\n\nIt contradicted the casting plan:\n"
            + "\n".join(f"- {v}" for v in violations)
            + "\n\nRewrite the voice description so it satisfies EVERY constraint exactly "
            "(state the correct gender, age band and accent explicitly, including a literal "
            f"age cue for {profile.get('age_band', 'unknown')!r}). Output the voice "
            "description text only."
        )
        text = self_description(await query_sonnet(repair, cache_root))
        violations = description_violations(text, profile)
        if not violations:
            return text
        # Deterministic last resort: if the model re-emitted sung-delivery wording, strip those clauses
        # programmatically so the result is guaranteed spoken-only rather than failing the whole pipeline.
        # Only the musical-delivery violation is auto-strippable; a gender/age/accent contradiction still
        # fails closed (a wrong-gender clip is worse than none).
        from src.voice_acoustic import add_planned_age_cue, strip_musical_delivery

        musical = [v for v in violations if "musical/sung delivery" in v]
        missing_age = [v for v in violations if v.endswith("age cue") and v.startswith("description has no")]
        if len(musical) + len(missing_age) == len(violations):
            candidate = strip_musical_delivery(text) if musical else text
            if candidate and missing_age:
                candidate = add_planned_age_cue(candidate, profile)
            if candidate and not description_violations(candidate, profile):
                fixes = (["removed residual sung-delivery wording"] if musical else []) + (
                    ["stated the planned age"] if missing_age else []
                )
                print(f"  {char_id}: {' and '.join(fixes)} deterministically")
                return candidate
        if attempt < DESCRIPTION_REPAIR_MAX_ATTEMPTS:
            print(f"  {char_id}: repair attempt {attempt} still contradicts ({'; '.join(violations)}) — re-asking")
    raise ValueError(
        f"voice description for {char_id} contradicts the cast plan after {DESCRIPTION_REPAIR_MAX_ATTEMPTS} repair attempts: "
        + "; ".join(violations)
    )


async def _voice_description_for_one(
    char_id: str,
    info: dict,
    plan: dict | None = None,
    cache_root: Path | str | None = None,
    project: Path | None = None,
) -> tuple[str, dict]:
    bio = info.get("bio") or info.get("description") or ""
    is_narrator = char_id == "narrator"
    role_hint = (
        (
            "Audiobook narrator. Focus on narration qualities: clarity, authority, "
            "warmth, pace, range for character voices."
        )
        if is_narrator
        else "Audiobook character voice for TTS cloning."
    )
    constraints = ""
    if plan is not None:
        constraints = f"""
CAST PLAN CONSTRAINTS (authoritative — the description MUST match all of these;
use "unknown" fields as freedom, never invent a value for them):
{_constraint_text(plan, char_id)}
"""
    prompt = f"""You are designing a voice for an audiobook character. Output a concise (60-100 word) voice description suitable for TTS voice cloning.

{role_hint}
{constraints}
Character id: {char_id}
Bio: {bio}

This description designs ONE short SPOKEN reference clip for every line the character says. Describe ordinary conversation: gender, age, accent/dialect, pitch, timbre, pace, emotion and distinctive speaking traits. A singer, musician, harper, bard or poet speaks in a plain conversational speaking voice with natural spoken intonation; profession and performance are not speech delivery. Describe one consistent speaking manner, using positive wording. Be specific about acoustic qualities. State gender, age and accent explicitly when the cast plan gives them. Never derive pitch, accent or timbre from race or ethnicity.

Output the voice description text only. No JSON, no preamble."""
    if is_narrator:
        # the narrator is a standing preference (deep male unless this book or
        # series explicitly overrides), not a bio-derived guess: its description
        # comes from the narrator policy so every future audiobook narrates
        # consistently and the contract is checkable
        from src import narrator_voice

        choice = (
            narrator_voice.resolve_for_project(project) if project is not None else narrator_voice.resolve()
        )
        return char_id, {"description": narrator_voice.description(choice)}
    text = await _validated_description(char_id, prompt, plan, cache_root)
    if not text:
        raise ValueError(f"empty voice description for {char_id}")
    return char_id, {"description": text}


# ##################################################################
# generate all voice descriptions
# per-character parallel calls (batched JSON triggers refusal), each one
# constrained by the same persisted whole-cast plan
async def generate_all_voice_descriptions(
    characters: dict,
    plan: dict | None = None,
    cache_root: Path | str | None = None,
    project: Path | None = None,
) -> dict:
    print(f"  voice descriptions: {len(characters)} parallel sonnet calls")
    results = await asyncio.gather(
        *(
            _voice_description_for_one(cid, characters[cid], plan, cache_root, project)
            for cid in sorted(characters)
        )
    )
    return {cid: desc for cid, desc in results}


# ##################################################################
# voices freshness
# voices.json is fresh while its fingerprint sidecar matches the current plan
def _voices_fresh(output_dir: Path, plan_fingerprint: dict) -> bool:
    sidecar = read_plan_sidecar(output_dir, SIDECAR_VOICES)
    if sidecar is None or sidecar.get("fingerprint") != plan_fingerprint:
        return False
    voices_path = output_dir / "voices.json"
    if not voices_path.is_file():
        return False
    try:
        voices = json.loads(voices_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return False
    plan = load_plan(output_dir)
    return (
        isinstance(voices, dict) and set(voices) == set(plan["characters"])
        and all(isinstance(v, dict) and isinstance(v.get("description"), str) and v["description"].strip() for v in voices.values())
        and artifact_matches_plan(output_dir, SIDECAR_VOICES, plan)
    )


# ##################################################################
# generate voices
# main entry point to create voices.json from characters.json; a fresh
# (plan-matching) voices.json is reused, a stale one is regenerated — never
# silently reused. voices.json itself stays a plain per-character map (no
# metadata keys): the binding lives in the sidecar so no consumer breaks.
async def generate_voices(output_dir: Path, cache_root: Path | str | None = None) -> Path:
    characters_path = output_dir / "characters.json"
    voices_path = output_dir / "voices.json"
    if not characters_path.exists():
        raise ValueError("characters.json not found")
    characters = json.loads(characters_path.read_text(encoding="utf-8"))
    plan = await ensure_cast_plan(output_dir, characters, cache_root)
    if _voices_fresh(output_dir, plan["fingerprint"]):
        return voices_path
    if voices_path.exists():
        if any((output_dir / "voices").glob("*.wav")) or any((output_dir / "audio").glob("*.wav")):
            raise ValueError(f"casting changed in {output_dir} with materialized voices/audio; archive or reimport the project to explicitly recast without mixing old and new voices")
        print("  cast plan changed — regenerating voice descriptions (was stale)")
    from src.series_voices import inherited_descriptions

    inherited = inherited_descriptions(output_dir, characters, plan)
    fresh = {cid: info for cid, info in characters.items() if cid not in inherited}
    voices = {**await generate_all_voice_descriptions(fresh, plan, cache_root, output_dir), **inherited}
    voices = {cid: voices[cid] for cid in sorted(voices)}
    voices_path.write_text(json.dumps(voices, indent=2), encoding="utf-8")
    write_plan_sidecar(output_dir, plan["fingerprint"], SIDECAR_VOICES)
    return voices_path


# ##################################################################
# generate voices sync
# synchronous wrapper for generate_voices
def generate_voices_sync(output_dir: Path, cache_root: Path | str | None = None) -> Path:
    return asyncio.run(generate_voices(output_dir, cache_root))
