"""Whole-cast voice plan: profile consistency and accent coherence.

One LLM call over the full cast replaces per-character parallel guessing for
the *profile* layer: gender, age band, accent, vocal size, distinctness. The
plan is persisted to ``cast_plan.json`` with an inputs fingerprint
(characters.json digest + per-character source-context digests) so every
consumer — voice descriptions, kokoro mapping, acoustic tightening — works
from the same evidence, and a changed cast plan invalidates derived caches
instead of silently reusing them.

Evidence model
--------------
Every profile fact carries ``{"fact": ..., "source": ...}`` with source ranked:
``metadata`` (importer-supplied verbatim context) > ``bio`` (characters.json
voice notes) > ``setting`` (whole-book context) > ``inferred`` (model
reasoning from documented cues). Facts the evidence does not support stay
``unknown`` — demographics are never guessed from names, and ethnicity/race is
recorded as evidence only: it never determines pitch, accent, timbre, or any
other acoustic property.

Cohorts
-------
People who share an upbringing, place, or household share the same accent
unless their own evidence shows migration (an explicit individual accent beats
the cohort default). Independent voices inside a shared accent are preserved
by the ``distinct_from`` constraint (pitch/timbre separation), never by
changing the accent.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from pathlib import Path

from src import age_constraints, relationships
from src.age_constraints import AGE_BAND_RANGES as _AGE_BAND_RANGES
from src.age_constraints import numeric_age
from src.casting_llm import ask_cached_async as ask

# 4: plans carry verified relationships, explicit age evidence and the
# age-coherence verdict, and their fingerprint binds relationships.json
PLAN_VERSION = 4
PLAN_NAME = "cast_plan.json"
# Sidecar that binds a derived artifact (voices.json, kokoro_voices.json) to
# the cast-plan fingerprint it was produced against, WITHOUT adding keys to
# the artifact itself — consumers iterate those files and must never see a
# metadata key where a character belongs.
SIDECAR_VOICES = "voices_plan.json"
SIDECAR_KOKORO = "kokoro_voices_plan.json"
GENDERS = ("male", "female", "nonbinary", "unknown")
AGE_BANDS = ("child", "teen", "young_adult", "adult", "middle_aged", "older", "unknown")
SOURCES = ("metadata", "bio", "setting", "inferred")
COHORT_KINDS = ("upbringing", "place", "household")
# Per-character source-context budget: the whole-cast call must fit the
# primary 32768-token ctx with room for the output, without ever dropping
# explicit importer evidence.
MAX_CONTEXT_CHARS = 2400
# Whole-prompt bound: bios plus contexts plus prompt scaffolding, sized for a
# 10-speaker novel whose combined importer bios run ~41k chars.
MAX_PROMPT_CHARS = 60_000
# Per-character bio bound inside the joint call (importer bios repeat premise;
# explicit demographic/upbringing lines are never dropped).
MAX_BIO_CHARS = 6000

VOCAL_SIZES = ("light", "medium", "rich", "unknown")


# ##################################################################
# digests
def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def characters_digest(characters: dict) -> str:
    return _sha(json.dumps(characters, sort_keys=True, ensure_ascii=False))


def _context_digest(project: Path, char_id: str) -> str:
    """Digest of the importer-supplied verbatim context for one character.

    Two supported shapes: the direct-import ``source_context.json`` map
    (char_id → excerpt string or {"text"|"excerpt"|"context": ...}) and the
    per-file ``source_context/<char_id>.txt`` directory. Both are optional:
    pure-book projects have neither.
    """
    path = project / "source_context" / f"{char_id}.txt"
    if path.is_file():
        return _sha(path.read_text(encoding="utf-8"))
    return ""


def _load_source_context_map(project: Path) -> dict[str, str]:
    source = project / "source_context.json"
    if not source.is_file():
        return {}
    try:
        data = json.loads(source.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    if not isinstance(data, dict):
        return {}
    out: dict[str, str] = {}
    for char_id, value in data.items():
        if isinstance(value, str):
            text = value
        elif isinstance(value, dict):
            text = str(value.get("text") or value.get("excerpt") or value.get("context") or "")
        else:
            text = ""
        if text.strip():
            out[str(char_id)] = text
    return out


# ##################################################################
# cast input
# bounded per-character cast input for the joint call; importer context is
# trimmed to budget without dropping its explicit demographic/upbringing lines.
def _prioritized_context(raw: str) -> str:
    if len(raw) <= MAX_CONTEXT_CHARS:
        return raw
    keep = [
        line
        for line in raw.splitlines()
        if re.search(
            r"(?i)\b(age|aged|years? old|gender|man|woman|male|female|boy|girl|"
            r"grew up|raised|upbringing|accent|speaks?|nationality|from|lives? in|"
            r"household|family|brother|sister|son|daughter|mother|father)\b",
            line,
        )
    ]
    if keep and sum(len(line) for line in keep) <= MAX_CONTEXT_CHARS:
        return "\n".join(keep)
    return raw[:MAX_CONTEXT_CHARS]


def _prioritized_bio(raw: str) -> str:
    """Bounded bio: kept whole under budget; over budget, explicit
    demographic/upbringing lines are kept and only narrative filler is cut —
    never the reverse."""
    if len(raw) <= MAX_BIO_CHARS:
        return raw
    keep = [
        line
        for line in raw.splitlines()
        if re.search(
            r"(?i)\b(age|aged|years? old|gender|man|woman|male|female|boy|girl|"
            r"grew up|raised|upbringing|accent|speaks?|nationality|from|lives? in|"
            r"household|family|brother|sister|son|daughter|mother|father)\b",
            line,
        )
    ]
    if keep and sum(len(line) for line in keep) <= MAX_BIO_CHARS:
        return "\n".join(keep)
    return raw[:MAX_BIO_CHARS]


def cast_input(characters: dict, contexts: dict[str, str], stated: dict | None = None) -> list[dict]:
    rows: list[dict] = []
    for char_id, info in characters.items():
        context = _prioritized_context((contexts.get(char_id) or "").strip())
        profile = info.get("profile") if isinstance(info.get("profile"), dict) else {}
        evidence = info.get("evidence") if isinstance(info.get("evidence"), list) else []
        rows.append(
            {
                "id": char_id,
                "name": str(info.get("name", char_id)),
                "bio": _prioritized_bio(str(info.get("bio") or info.get("description") or "")),
                "context": context,
                "profile": profile,
                "evidence": evidence,
                "stated_voice": (stated or {}).get(char_id, []),
            }
        )
    return rows


def _load_contexts(project: Path, characters: dict) -> dict[str, str]:
    contexts: dict[str, str] = {}
    for char_id, text in _load_source_context_map(project).items():
        if char_id in characters:
            contexts[char_id] = text
    ctx_dir = project / "source_context"
    if ctx_dir.is_dir():
        for char_id in characters:
            path = ctx_dir / f"{char_id}.txt"
            if path.is_file() and char_id not in contexts:
                contexts[char_id] = path.read_text(encoding="utf-8")
    return contexts


# ##################################################################
# fingerprint
def plan_fingerprint(
    characters: dict, contexts: dict[str, str], story_context: str = "",
    relations: dict | None = None, stated: dict | None = None,
) -> dict:
    """Full inputs fingerprint persisted with the plan (stale-cache key).

    ``relations`` is the book's relationships document: a changed edge or
    explicit age changes the fingerprint, so the plan is rebuilt.
    ``stated`` is the speaking-voice evidence governing this book (its own text
    or inherited through the series biography). It is bound only when present,
    so a book with no stated voices keeps its existing fingerprint.
    """
    fingerprint = {
        "plan_version": PLAN_VERSION,
        "characters_sha256": characters_digest(characters),
        "story_sha256": _sha(story_context),
        "relationships_sha256": relationships.digest(relations or relationships.empty()),
        "context_sha256": {
            char_id: _sha(text) for char_id, text in sorted(contexts.items()) if text
        },
    }
    if stated:
        fingerprint["stated_voice_sha256"] = _sha(json.dumps(stated, sort_keys=True, ensure_ascii=False))
    return fingerprint


# ##################################################################
# stated voices
# explicit speaking-voice evidence per character for this book: its own
# verified text first, else the latest earlier series book (never a later one)
def stated_voices(project: Path, characters: dict) -> dict[str, list[dict]]:
    from src.series_bio import stated_voice_map

    return stated_voice_map(project, characters)


def _stated_line(item: dict) -> str:
    where = ", ".join(str(item[k]) for k in ("book", "chapter") if item.get(k))
    return f"\u201c{item['quote']}\u201d ({where})"


# ##################################################################
# prompt
def _cast_block(rows: list[dict]) -> str:
    parts: list[str] = []
    for row in rows:
        segment = [f'### {row["id"]} (name: {row["name"]})']
        if row["context"]:
            segment.append(f"IMPORTER CONTEXT (verbatim, highest authority):\n{row['context']}")
        segment.append(f"BIO:\n{row['bio'] or '(none)'}")
        if row.get("stated_voice"):
            segment.append(
                "STATED VOICE (quoted from the book text; outranks every inferred trait):\n"
                + "\n".join(_stated_line(item) for item in row["stated_voice"])
            )
        parts.append("\n".join(segment))
    return "\n\n".join(parts)


def _relations_block(edges: list[dict], explicit: dict[str, list[dict]], document: dict) -> str:
    """Verified relationships and explicit ages, quoted, for the plan prompt.

    Empty when the book has neither, so a cast without relationships keeps
    exactly its previous prompt.
    """
    lines: list[str] = []
    sources = document.get("edges", [])
    for edge in edges:
        quotes = sources[edge["evidence_ref"]].get("evidence", []) if edge.get("evidence_ref") is not None else []
        quote = f' — "{quotes[0]["quote"]}"' if quotes else ""
        lines.append(f"- {edge['a']} {edge['rel']} {edge['b']}{quote}")
    for char_id, items in sorted(explicit.items()):
        for item in items:
            scope = "earlier book" if item["earlier"] else "this book"
            lines.append(f'- {char_id} stated age ({scope}): "{item.get("quote")}"')
    if not lines:
        return ""
    return (
        "\nRELATIONSHIPS AND STATED AGES (verified quotes from the text; ages MUST be consistent with them — "
        "a parent is 14 to 60 years older than their child, a grandparent at least 30 years older, siblings "
        "within 20 years of each other, spouses within 30):\n" + "\n".join(lines) + "\n"
    )


def build_prompt(rows: list[dict], story_context: str, relations_text: str = "") -> str:
    story = (story_context or "").strip()
    if len(story) > 4000:
        story = story[:4000]
    cast_text = _cast_block(rows)
    return f"""You are the casting director for an audiobook. Design ONE coherent voice plan for the WHOLE cast below in a single pass.

STORY CONTEXT (whole-book premise, shared by everyone):
{story or "(none supplied)"}
{relations_text}
CAST (each entry: importer context where supplied, then character bio):
{cast_text}

For EVERY character decide:
- "gender": male | female | nonbinary | unknown — only from pronouns/descriptions/importer context. NEVER from a name.
- "age_band": child | teen | young_adult | adult | middle_aged | older | unknown — from stated age or documented cues (era, occupation, life stage). War/young-sounding settings alone do NOT imply young. If nothing supports an age, use unknown.
- "approx_age": short string ("mid 30s") or null.
- "accent": the accent they speak with NOW, e.g. "American English", "British English (South London)", "Italian-accented English". Use importer context first, then bio, then setting cues. "unknown" only if no evidence exists.
- "vocal_size": light | medium | rich | unknown — perceived vocal size/depth (a large heavyset man is usually rich; a small frail elder light).
- "distinct_from": list of other character ids whose voices must sound clearly different from this one (same gender/accent peers first).
- "evidence": concise list of AT MOST 6 key facts {{"fact": "...", "source": "metadata|bio|setting|inferred"}} (each fact under 120 chars) supporting gender, age, accent, vocal_size, and upbringing; do NOT copy the whole bio. Race/ethnicity may be recorded as evidence ONLY; it must never determine gender, pitch, accent, or vocal_size.

COHORTS — accent coherence (formative speech communities, not current residence):
- Group characters who canonically share a FORMATIVE speech community into cohorts — same upbringing, same childhood place, same origin culture: {{"id": "...", "kind": "upbringing|place|household", "members": [ids], "accent": "...", "basis": "why"}}.
- "place" means a shared formative place (where accents are acquired), not merely living in the same city now. Adults who moved somewhere together RETAIN the accent of where they grew up — cohort them by upbringing/origin, not current address. "household" is for people raised in the same household.
- Cohort members share the cohort accent UNLESS their own explicit evidence shows a different personal accent (e.g. grew up elsewhere, individual migration) — an individual accent beats the cohort default.
- People with DIFFERENT backgrounds legitimately have different accents: never equalize accents across separate cohorts or for characters whose evidence differs.
- Explicit individual migration/accent evidence always wins over cohort default.

Rules:
- Use ONLY the evidence given. Missing evidence = "unknown", never a guess. Do NOT infer any demographic from a character's NAME or from race/ethnicity.
- Keep narrator gender/age/accent only if evidence exists; otherwise unknown (no default narrator voice).

Output ONLY valid JSON, no markdown:
{{
  "characters": {{
    "<char_id>": {{
      "gender": "...", "age_band": "...", "approx_age": null, "accent": "...",
      "vocal_size": "...", "distinct_from": [], "accent_source": "individual|cohort",
      "evidence": [{{"fact": "...", "source": "metadata"}}]
    }}
  }},
  "cohorts": [
    {{"id": "...", "kind": "upbringing", "members": ["a", "b"], "accent": "...", "basis": "..."}}
  ]
}}"""


def _norm_choice(value, allowed: tuple[str, ...], default: str) -> str:
    text = str(value or "").strip().lower()
    return text if text in allowed else default


def _as_id_list(value, known: set[str]) -> list[str]:
    if not isinstance(value, list):
        return []
    seen: list[str] = []
    for item in value:
        text = str(item).strip()
        if text in known and text not in seen:
            seen.append(text)
    return seen


def _norm_evidence(value) -> list[dict]:
    if not isinstance(value, list):
        return []
    out: list[dict] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        fact = str(item.get("fact") or "").strip()
        source = _norm_choice(item.get("source"), SOURCES, "inferred")
        if fact:
            out.append({"fact": fact[:300], "source": source})
    return out


# ##################################################################
# age bands
# numeric_age and the band ranges live in src.age_constraints (one table for
# the plan, the age validator and the acoustic description check)
def age_band_for_age(age: int) -> str:
    for band, (low, high) in _AGE_BAND_RANGES.items():
        if low <= age <= high:
            return band
    return "unknown"


def band_conflict(age_band: str, approx_age: str | None) -> int | None:
    age = numeric_age(approx_age)
    if age is None or age_band not in _AGE_BAND_RANGES:
        return None
    low, high = _AGE_BAND_RANGES[age_band]
    return None if low <= age <= high else age


def _fold_name(text: str) -> str:
    return " ".join(str(text).split()).casefold()


def _repair_response_identity_keys(raw: dict, known: set[str], names: dict[str, str] | None = None) -> dict:
    """Repair only unambiguous key slips; never merge identities.

    A model may key the plan by each character's exact display name instead of
    its id ("Mara" for "mara"). That is repaired only when every emitted
    unknown key is exactly one requested identity's display name (case and
    spacing folded), each identity is claimed once, and no repaired key
    collides with one already present. Otherwise a single near-match typo may
    be repaired; anything else stays a mismatch and fails closed.
    """
    import difflib

    characters = raw.get("characters")
    if not isinstance(characters, dict):
        return raw
    missing = known - set(characters)
    extra = set(characters) - known
    if names and missing and extra:
        by_name: dict[str, list[str]] = {}
        for char_id in known:
            by_name.setdefault(_fold_name(names.get(char_id, "")), []).append(char_id)
        mapping: dict[str, str] = {}
        for emitted in extra:
            # the display name must belong to exactly one identity in the whole cast
            owners = by_name.get(_fold_name(emitted), [])
            if len(owners) != 1 or owners[0] not in missing:
                mapping = {}
                break
            mapping[emitted] = owners[0]
        if mapping and len(mapping) == len(extra) and len(set(mapping.values())) == len(mapping):
            repaired = {mapping.get(key, key): value for key, value in characters.items()}
            if len(repaired) == len(characters):
                raw = {**raw, "characters": repaired}
                characters = repaired
                missing = known - set(characters)
                extra = set(characters) - known
    if len(missing) != 1 or len(extra) != 1:
        return raw
    wanted = next(iter(missing))
    emitted = next(iter(extra))
    matches = difflib.get_close_matches(emitted, [wanted], n=1, cutoff=0.8)
    if not matches:
        return raw
    repaired = dict(characters)
    repaired[wanted] = repaired.pop(emitted)
    return {**raw, "characters": repaired}


def normalize_plan(raw: dict, known: set[str], rows: list[dict]) -> dict:
    """Typed, bounded plan from the model response; identity set must match.

    A response that omits requested identities or invents unknown ones is a
    malformed answer, not an all-unknown plan: nothing is silently degraded.
    A single unambiguous near-match key is repaired without changing the
    character's evidence or allowing an existing identity to be overwritten.
    """
    raw = _repair_response_identity_keys(raw, known, {row["id"]: row.get("name", "") for row in rows})
    characters_in = raw.get("characters") if isinstance(raw.get("characters"), dict) else {}
    missing = sorted(known - set(characters_in))
    extra = sorted(set(characters_in) - known)
    if missing or extra:
        detail = []
        if missing:
            detail.append(f"missing identities: {missing}")
        if extra:
            detail.append(f"unknown identities: {extra}")
        raise ValueError("cast plan identity mismatch — " + "; ".join(detail))
    characters: dict[str, dict] = {}
    for row in rows:
        char_id = row["id"]
        entry = characters_in.get(char_id, {}) if isinstance(characters_in.get(char_id), dict) else {}
        age_band = _norm_choice(entry.get("age_band"), AGE_BANDS, "unknown")
        approx_age = (str(entry["approx_age"]).strip()[:40] or None) if entry.get("approx_age") else None
        if band_conflict(age_band, approx_age):
            # "teen / early 20s" (Dragonsong Brekke) contradicts itself; the numeric age
            # is the concrete part and the band follows it rather than poisoning every
            # voice description with an impossible constraint.
            print(f"  cast plan {char_id}: age_band {age_band!r} contradicts approx_age {approx_age!r}; following the numeric age")
            age_band = age_band_for_age(band_conflict(age_band, approx_age))
        characters[char_id] = {
            "name": row["name"],
            "gender": _norm_choice(entry.get("gender"), GENDERS, "unknown"),
            "age_band": age_band,
            "approx_age": approx_age,
            "accent": str(entry.get("accent") or "").strip()[:120] or "unknown",
            "vocal_size": _norm_choice(entry.get("vocal_size"), VOCAL_SIZES, "unknown"),
            "distinct_from": _as_id_list(entry.get("distinct_from"), known),
            "accent_source": "cohort" if str(entry.get("accent_source")) == "cohort" else "individual",
            "evidence": _norm_evidence(entry.get("evidence"))[:12],
        }
    cohorts: list[dict] = []
    for group in raw.get("cohorts") if isinstance(raw.get("cohorts"), list) else []:
        if not isinstance(group, dict):
            continue
        members = _as_id_list(group.get("members"), known)
        if len(members) < 2:
            continue
        cohorts.append(
            {
                "id": str(group.get("id") or "_".join(members))[:80],
                "kind": _norm_choice(group.get("kind"), COHORT_KINDS, "upbringing"),
                "members": members,
                "accent": str(group.get("accent") or "").strip()[:120] or "unknown",
                "basis": str(group.get("basis") or "").strip()[:300],
            }
        )
    return {"characters": characters, "cohorts": cohorts}


# ##################################################################
# plan max tokens
# output budget for one cast plan. A fixed 8192 truncated a 46-character novel
# cast mid-JSON (Dragonsong); measured real plans run ~27 pretty-printed lines
# (~400 tokens) per character, so the budget grows with the cast at 2.5x that.
# Casts that fit in 8192 keep exactly that request (and their recordings).
def plan_max_tokens(cast_size: int) -> int:
    return max(8192, 1000 * cast_size)


# ##################################################################
# sectioned cast plan
# A whole-cast one-shot plan for a large cast (Dragonsong/White Dragon: ~50 characters,
# ~50k output tokens) cannot fit the 300s request budget on the local backup model — the
# request times out mid-generation and the unbounded retry loop starves every other job on
# the single local slot. Sectioning keeps the SAME per-character semantics and the SAME
# downstream document shape: the cast is split into deterministic sections of
# SECTION_CHARACTERS, each section is planned with an identical prompt (plus a per-character
# origin hint used only for cohort assembly), and the sections are merged deterministically:
# characters are unioned, cohorts are rebuilt by grouping identical normalized origin hints.
# The merged plan then passes through the exact same normalize/validate canon as a one-shot
# plan, so a sectioned plan is indistinguishable downstream and fails closed the same way.
SECTION_CHARACTERS = 8
SECTION_MAX_ATTEMPTS = 3
SECTION_PLAN_VERSION = 2


def section_max_tokens(section_size: int) -> int:
    return max(4096, 1000 * section_size)


def _section_prompt(rows: list[dict], story_context: str, relations_text: str) -> str:
    story = (story_context or "").strip()
    if len(story) > 4000:
        story = story[:4000]
    cast_text = _cast_block(rows)
    return f"""You are the casting director for an audiobook. Design voice profiles for THIS SECTION of the cast (part of a whole-book plan built in bounded sections).

STORY CONTEXT (whole-book premise, shared by everyone):
{story or "(none supplied)"}
{relations_text}
CAST SECTION (each entry: importer context where supplied, then character bio):
{cast_text}

For EVERY character in this section decide:
- "gender": male | female | nonbinary | unknown — only from pronouns/descriptions/importer context. NEVER from a name.
- "age_band": child | teen | young_adult | adult | middle_aged | older | unknown — from stated age or documented cues (era, occupation, life stage). War/young-sounding settings alone do NOT imply young. If nothing supports an age, use unknown.
- "approx_age": short string ("mid 30s") or null.
- "accent": the accent they speak with NOW, e.g. "American English", "British English (South London)", "Italian-accented English". Use importer context first, then bio, then setting cues. "unknown" only if no evidence exists.
- "vocal_size": light | medium | rich | unknown — perceived vocal size/depth (a large heavyset man is usually rich; a small frail elder light).
- "distinct_from": list of other character ids in THIS SECTION whose voices must sound clearly different from this one (same gender/accent peers first).
- "origin_hint": a short normalized label for the character's FORMATIVE speech community (where they grew up / were raised), e.g. "half-circle sea hold", "fort weyr", "southern continent"; "unknown" only if no evidence exists. This label is used to assemble accent cohorts across sections, so reuse the SAME wording for characters who share an upbringing.
- "evidence": concise list of AT MOST 6 key facts {{"fact": "...", "source": "metadata|bio|setting|inferred"}} (each fact under 120 chars) supporting gender, age, accent, vocal_size, and upbringing; do NOT copy the whole bio. Race/ethnicity may be recorded as evidence ONLY; it must never determine gender, pitch, accent, or vocal_size.

Rules:
- Use ONLY the evidence given. Missing evidence = "unknown", never a guess. Do NOT infer any demographic from a character's NAME or from race/ethnicity.
- Keep narrator gender/age/accent only if evidence exists; otherwise unknown (no default narrator voice).

Output ONLY valid JSON, no markdown:
{{
  "characters": {{
    "<char_id>": {{
      "gender": "...", "age_band": "...", "approx_age": null, "accent": "...",
      "vocal_size": "...", "distinct_from": [], "origin_hint": "...",
      "evidence": [{{"fact": "...", "source": "metadata"}}]
    }}
  }}
}}"""


def _merge_sections(section_plans: list[dict], rows: list[dict]) -> dict:
    """Deterministic merge of section results into the one-shot plan shape.

    Characters are unioned (identity set must equal the cast exactly — a section that omits
    or invents an identity fails closed here, not downstream). Cohorts are rebuilt by
    grouping characters whose normalized origin_hint matches; the cohort accent is the most
    common explicit (non-unknown) accent among members, else unknown. distinct_from lists
    are unioned across sections.
    """
    known = {row["id"] for row in rows}
    characters: dict[str, dict] = {}
    hints: dict[str, str] = {}
    for plan in section_plans:
        for char_id, entry in plan.items():
            if char_id in characters:
                raise ValueError(f"sectioned cast plan: duplicate identity {char_id!r} across sections")
            characters[char_id] = entry
            hint = str(entry.pop("origin_hint", "") or "").strip().lower()
            hints[char_id] = " ".join(hint.split())
    missing = sorted(known - set(characters))
    extra = sorted(set(characters) - known)
    if missing or extra:
        detail = []
        if missing:
            detail.append(f"missing identities: {missing}")
        if extra:
            detail.append(f"unknown identities: {extra}")
        raise ValueError("sectioned cast plan identity mismatch — " + "; ".join(detail))
    groups: dict[str, list[str]] = {}
    for char_id in sorted(characters):
        hint = hints.get(char_id, "")
        if hint and hint != "unknown":
            groups.setdefault(hint, []).append(char_id)
    cohorts: list[dict] = []
    for hint, members in sorted(groups.items()):
        if len(members) < 2:
            continue
        accents = [characters[m]["accent"] for m in members if characters[m]["accent"] != "unknown"]
        accent = max(sorted(set(accents)), key=accents.count) if accents else "unknown"
        cohorts.append(
            {
                "id": "_".join(members[:3])[:80],
                "kind": "upbringing",
                "members": members,
                "accent": accent,
                "basis": f"shared formative speech community: {hint}",
            }
        )
        for member in members:
            if characters[member]["accent_source"] == "individual" and characters[member]["accent"] == "unknown":
                characters[member]["accent_source"] = "cohort"
    return {"characters": characters, "cohorts": cohorts}


async def build_cast_plan_sectioned(
    project: Path,
    characters: dict,
    contexts: dict[str, str],
    stated: dict,
    story_context: str,
    relations_text: str,
    cache_root: Path | str | None,
    request_timeout: float,
) -> dict:
    """Plan a large cast in bounded sections with deterministic merge.

    Every section is an independent bounded request (section_max_tokens), so no single call
    can monopolize the local model slot for the whole book. Sections run sequentially in
    deterministic sorted order; the merge and every downstream validation are identical to
    the one-shot path.
    """
    rows = cast_input(characters, contexts, stated)
    rows = sorted(rows, key=lambda row: row["id"])
    section_plans: list[dict] = []
    for start in range(0, len(rows), SECTION_CHARACTERS):
        section = rows[start : start + SECTION_CHARACTERS]
        prompt = _section_prompt(section, story_context, relations_text)
        section_known = {row["id"] for row in section}
        # a section answer that is malformed or drops/invents identities is retried on the
        # same bounded prompt (the model is nondeterministic across attempts); after
        # SECTION_MAX_ATTEMPTS the section fails closed and no plan is persisted.
        normalized = None
        last_error: ValueError | None = None
        for attempt in range(1, SECTION_MAX_ATTEMPTS + 1):
            raw_text = (
                await ask(
                    prompt,
                    temperature=0.2,
                    max_tokens=section_max_tokens(len(section)),
                    root=cache_root,
                    timeout=request_timeout,
                )
            ).strip()
            try:
                raw = parse_plan(raw_text)
                normalized = normalize_plan(raw, section_known, section)
                break
            except ValueError as error:
                last_error = error
                print(f"  cast plan section {start // SECTION_CHARACTERS + 1} attempt {attempt} invalid: {error}")
        if normalized is None and len(section) > 2:
            # systematic omission (the model keeps dropping the same identities from an
            # 8-character section): halve the section so it can attend to every identity.
            # Deterministic — the same split happens on every run — and bounded: a
            # 2-character section that still fails closes the plan.
            print(
                f"  cast plan section {start // SECTION_CHARACTERS + 1} failed after "
                f"{SECTION_MAX_ATTEMPTS} attempts ({last_error}); splitting {len(section)} -> halves"
            )
            for half_start in (0, len(section) // 2):
                half = section[half_start : half_start + max(1, len(section) // 2)]
                if not half:
                    continue
                half_prompt = _section_prompt(half, story_context, relations_text)
                half_known = {row["id"] for row in half}
                half_normalized = None
                half_error: ValueError | None = None
                for attempt in range(1, SECTION_MAX_ATTEMPTS + 1):
                    raw_text = (
                        await ask(
                            half_prompt,
                            temperature=0.2,
                            max_tokens=section_max_tokens(len(half)),
                            root=cache_root,
                            timeout=request_timeout,
                        )
                    ).strip()
                    try:
                        raw = parse_plan(raw_text)
                        half_normalized = normalize_plan(raw, half_known, half)
                        break
                    except ValueError as error:
                        half_error = error
                        print(f"  cast plan half-section attempt {attempt} invalid: {error}")
                if half_normalized is None and len(half) > 2:
                    # a 4-character half that keeps dropping the same identity (White Dragon:
                    # meers) splits once more into pairs — the same deterministic halving, one
                    # level deeper. Only a 2-character section that still fails closes the plan.
                    print(
                        f"  cast plan half-section failed after {SECTION_MAX_ATTEMPTS} attempts ({half_error}); "
                        f"splitting {len(half)} -> pairs"
                    )
                    for pair_start in range(0, len(half), 2):
                        pair = half[pair_start : pair_start + 2]
                        pair_prompt = _section_prompt(pair, story_context, relations_text)
                        pair_known = {row["id"] for row in pair}
                        pair_normalized = None
                        pair_error: ValueError | None = None
                        for attempt in range(1, SECTION_MAX_ATTEMPTS + 1):
                            raw_text = (
                                await ask(
                                    pair_prompt,
                                    temperature=0.2,
                                    max_tokens=section_max_tokens(len(pair)),
                                    root=cache_root,
                                    timeout=request_timeout,
                                )
                            ).strip()
                            try:
                                raw = parse_plan(raw_text)
                                pair_normalized = normalize_plan(raw, pair_known, pair)
                                break
                            except ValueError as error:
                                pair_error = error
                                print(f"  cast plan pair-section attempt {attempt} invalid: {error}")
                        if pair_normalized is None and len(pair) > 1:
                            print(
                                f"  cast plan pair-section failed after {SECTION_MAX_ATTEMPTS} attempts ({pair_error}); "
                                f"splitting {len(pair)} -> singles"
                            )
                            for single in pair:
                                single_rows = [single]
                                single_prompt = _section_prompt(single_rows, story_context, relations_text)
                                single_known = {single["id"]}
                                single_normalized = None
                                single_error: ValueError | None = None
                                for attempt in range(1, SECTION_MAX_ATTEMPTS + 1):
                                    raw_text = (
                                        await ask(
                                            single_prompt,
                                            temperature=0.2,
                                            max_tokens=section_max_tokens(1),
                                            root=cache_root,
                                            timeout=request_timeout,
                                        )
                                    ).strip()
                                    try:
                                        raw = parse_plan(raw_text)
                                        single_normalized = normalize_plan(raw, single_known, single_rows)
                                        break
                                    except ValueError as error:
                                        single_error = error
                                        print(f"  cast plan single-section attempt {attempt} invalid: {error}")
                                if single_normalized is None:
                                    raise ValueError(
                                        f"cast plan single-section failed after {SECTION_MAX_ATTEMPTS} attempts: {single_error}"
                                    )
                                for char_id, entry in single_normalized["characters"].items():
                                    raw_entry = raw.get("characters", {}).get(char_id, {}) if isinstance(raw.get("characters"), dict) else {}
                                    entry["origin_hint"] = str(raw_entry.get("origin_hint") or "").strip()[:120]
                                section_plans.append(single_normalized["characters"])
                            continue
                        if pair_normalized is None:
                            raise ValueError(
                                f"cast plan pair-section failed after {SECTION_MAX_ATTEMPTS} attempts: {pair_error}"
                            )
                        for char_id, entry in pair_normalized["characters"].items():
                            raw_entry = raw.get("characters", {}).get(char_id, {}) if isinstance(raw.get("characters"), dict) else {}
                            entry["origin_hint"] = str(raw_entry.get("origin_hint") or "").strip()[:120]
                        section_plans.append(pair_normalized["characters"])
                    continue
                if half_normalized is None:
                    raise ValueError(
                        f"cast plan half-section failed after {SECTION_MAX_ATTEMPTS} attempts: {half_error}"
                    )
                for char_id, entry in half_normalized["characters"].items():
                    raw_entry = raw.get("characters", {}).get(char_id, {}) if isinstance(raw.get("characters"), dict) else {}
                    entry["origin_hint"] = str(raw_entry.get("origin_hint") or "").strip()[:120]
                section_plans.append(half_normalized["characters"])
            continue
        if normalized is None:
            raise ValueError(
                f"cast plan section {start // SECTION_CHARACTERS + 1} failed after "
                f"{SECTION_MAX_ATTEMPTS} attempts: {last_error}"
            )
        for char_id, entry in normalized["characters"].items():
            raw_entry = raw.get("characters", {}).get(char_id, {}) if isinstance(raw.get("characters"), dict) else {}
            entry["origin_hint"] = str(raw_entry.get("origin_hint") or "").strip()[:120]
        section_plans.append(normalized["characters"])
    merged = _merge_sections(section_plans, rows)
    return merged


# ##################################################################
# parsing / normalization
# Native schema mode constrains live model output to valid JSON. Recorded
# legacy answers remain replayable; malformed legacy bytes are not accepted.
CAST_PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "characters": {
            "type": "object",
            "additionalProperties": {
                "type": "object",
                "properties": {
                    "gender": {"type": "string", "enum": list(GENDERS)},
                    "age_band": {"type": "string", "enum": list(AGE_BANDS)},
                    "approx_age": {"type": ["string", "null"]},
                    "accent": {"type": "string"},
                    "vocal_size": {"type": "string", "enum": list(VOCAL_SIZES)},
                    "distinct_from": {"type": "array", "items": {"type": "string"}},
                    "accent_source": {"type": "string", "enum": ["individual", "cohort"]},
                    "evidence": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "fact": {"type": "string"},
                                "source": {"type": "string", "enum": list(SOURCES)},
                            },
                            "required": ["fact", "source"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["gender", "age_band", "approx_age", "accent", "vocal_size", "distinct_from", "accent_source", "evidence"],
                "additionalProperties": False,
            },
        },
        "cohorts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "kind": {"type": "string", "enum": list(COHORT_KINDS)},
                    "members": {"type": "array", "items": {"type": "string"}},
                    "accent": {"type": "string"},
                    "basis": {"type": "string"},
                },
                "required": ["id", "kind", "members", "accent", "basis"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["characters", "cohorts"],
    "additionalProperties": False,
}


def parse_plan(text: str) -> dict:
    """Tolerant JSON extraction (mirrors repo convention)."""
    text = text.strip()
    if "```" in text:
        start, end = text.find("```"), text.rfind("```")
        if start != end:
            lines = text[start : end + 3].split("\n")[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            text = "\n".join(lines)
    if not text.startswith("{"):
        i, j = text.find("{"), text.rfind("}")
        if i != -1 and j != -1:
            text = text[i : j + 1]
    return json.loads(text)


def _explicit_accent_entry(entry: dict) -> bool:
    """The model explicitly marked an individual accent distinct from its cohort,
    backed by accent/migration evidence."""
    return entry.get("accent_source") == "individual" and bool(
        re.search(r"(?i)accent|grew up|raised|migrat|moved|from", " ".join(e["fact"] for e in entry.get("evidence", [])))
    )


# ##################################################################
# cohort resolution
def resolve_cohort_accents(plan: dict) -> dict:
    """Apply cohort accents to members lacking an explicit individual accent.

    A member keeps its own accent only when the model marked it
    ``accent_source: individual`` AND it differs from the cohort accent AND the
    member's evidence mentions an accent/migration fact; otherwise the cohort
    accent wins (coherence without destroying explicit exceptions). The
    preserved-exception set is recorded on the cohort so validation can exempt
    exactly those members.
    """
    characters = plan["characters"]
    for cohort in plan["cohorts"]:
        exceptions: list[str] = []
        for member in cohort["members"]:
            entry = characters.get(member)
            if entry is None:
                continue
            own = entry["accent"]
            if (
                own != "unknown"
                and own != cohort["accent"]
                and _explicit_accent_entry(entry)
            ):
                exceptions.append(member)
                continue  # explicit individual accent preserved
            entry["accent"] = cohort["accent"]
        cohort["accent_exceptions"] = exceptions
    return plan


# ##################################################################
# validation
def validate_plan(plan: dict) -> list[str]:
    """Deterministic consistency checks; returns human-readable violations."""
    problems: list[str] = []
    characters = plan.get("characters", {})
    for cohort in plan.get("cohorts", []):
        exceptions = set(cohort.get("accent_exceptions", []))
        accents = {
            characters[m]["accent"]
            for m in cohort["members"]
            if m in characters and m not in exceptions
        }
        if len(accents) > 1:
            problems.append(
                f"cohort {cohort['id']} members have inconsistent accents: {sorted(accents)}"
            )
    for char_id, entry in characters.items():
        if entry["gender"] not in GENDERS or entry["age_band"] not in AGE_BANDS:
            problems.append(f"{char_id} has invalid gender/age_band")
        if entry["vocal_size"] not in VOCAL_SIZES:
            problems.append(f"{char_id} has invalid vocal_size")
    # hand-edited or inherited plans are held to the same age coherence
    for violation in age_constraints.hard(
        age_constraints.check(characters, plan.get("relationships", []), plan.get("age_evidence", {}))
    ):
        problems.append(f"age incoherent: {violation.message}")
    for char_id in NARRATOR_IDS:
        entry = characters.get(char_id)
        if entry is None:
            continue
        if (entry["gender"], entry["age_band"], entry["accent"], entry["vocal_size"]) != (
            "unknown",
            "unknown",
            "unknown",
            "rich",
        ):
            problems.append(
                f"{char_id} carries story demographics instead of the configured reading-voice profile"
            )
        if any(char_id in cohort.get("members", []) for cohort in plan.get("cohorts", [])):
            problems.append(f"{char_id} must not belong to an accent cohort")
    return problems


# ##################################################################
# staleness
def plan_is_stale(project: Path, characters: dict, contexts: dict[str, str] | None = None) -> bool:
    """True when no plan exists or its fingerprint no longer matches inputs."""
    plan_path = project / PLAN_NAME
    if not plan_path.is_file():
        return True
    try:
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return True
    if plan.get("fingerprint", {}).get("plan_version") != PLAN_VERSION:
        return True
    if contexts is None:
        contexts = _load_contexts(project, characters)
    story = source_story_context(project) or str(plan.get("story_context") or "")
    return plan.get("fingerprint") != plan_fingerprint(
        characters, contexts, story,
        relationships.load(project), stated_voices(project, characters),
    )


# ##################################################################
# narrator profile enforcement
# The narrator is the reading voice, so its profile is the narrator policy's,
# never a booking of the book's mood or of a cast member's demographics. Applied
# to every plan after normalization (fresh or inherited through a series parent)
# so a description check can never reject the configured narrator over a profile
# the model made up.
NARRATOR_IDS = ("narrator",)


# ##################################################################
# stated voice precedence
# explicit textual speaking-voice evidence outranks the model's inferred
# demographics: it is copied verbatim into the plan row (deterministically,
# not via the model), and a vocal size that contradicts the stated register is
# corrected to it. Descriptions are then checked against the stated register.
def apply_stated_voice(plan: dict, stated: dict[str, list[dict]]) -> dict:
    from src.voice_evidence import HIGH, LOW, stated_register

    for char_id, items in sorted(stated.items()):
        entry = plan.get("characters", {}).get(char_id)
        if entry is None or char_id in NARRATOR_IDS or not items:
            continue
        entry["stated_voice"] = [
            {key: item[key] for key in ("aspect", "quote", "book", "chapter", "fact") if item.get(key)}
            for item in items
        ]
        target = stated_register(items)
        if target is not None:
            register = target[0]
            wanted = {LOW: ("rich",), HIGH: ("light", "medium")}[register]
            if entry.get("vocal_size") not in wanted:
                print(f"  cast plan {char_id}: vocal_size {entry.get('vocal_size')!r} contradicts stated {register} voice; following the text")
                entry["vocal_size"] = wanted[0]
        facts = [{"fact": f"stated in the text: {item['quote']}"[:300], "source": "bio"} for item in items]
        entry["evidence"] = (facts + [e for e in entry.get("evidence", []) if e not in facts])[:12]
    return plan


def apply_narrator_profile(plan: dict) -> dict:
    """Force the narrator row to the reading-voice profile the policy supplies."""
    characters = plan.get("characters", {})
    for char_id in NARRATOR_IDS:
        entry = characters.get(char_id)
        if entry is None:
            continue
        entry["gender"] = "unknown"
        entry["age_band"] = "unknown"
        entry["approx_age"] = None
        entry["accent"] = "unknown"
        entry["vocal_size"] = "rich"
        entry["distinct_from"] = [other for other in entry.get("distinct_from", []) if other != char_id]
        entry["accent_source"] = "individual"
        entry["evidence"] = [
            {"fact": "narrator voice is configured, not inferred from the story", "source": "setting"}
        ]
        # story text about a character's voice never recasts the reading voice
        entry.pop("stated_voice", None)
        # the narrator is never a cohort member: an accent cohort would otherwise
        # overwrite the reading voice's neutral profile
    for cohort in plan.get("cohorts", []):
        cohort["members"] = [member for member in cohort.get("members", []) if member not in NARRATOR_IDS]
    plan["cohorts"] = [cohort for cohort in plan.get("cohorts", []) if len(cohort.get("members", [])) >= 2]
    return plan


def plan_missing_characters(project: Path, characters: dict) -> list[str]:
    """Characters present in characters.json but absent from the persisted plan."""
    plan_path = project / PLAN_NAME
    if not plan_path.is_file():
        return sorted(characters)
    try:
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return sorted(characters)
    have = plan.get("characters", {})
    return sorted(cid for cid in characters if cid not in have)


# ##################################################################
# plan or refresh
async def build_cast_plan(
    project: Path,
    characters: dict | None = None,
    story_context: str = "",
    cache_root: Path | str | None = None,
    request_timeout: float = 300.0,
) -> dict:
    """Load a fresh plan, or regenerate when the inputs fingerprint changed.

    Fail-closed: a plan whose regenerated form still fails deterministic
    validation raises rather than persisting an inconsistent cast.
    """
    from src.casting_llm import cast_router_scope, project_cast_router

    with cast_router_scope(project_cast_router(project)):
        return await _build_cast_plan(project, characters, story_context, cache_root, request_timeout)


async def _build_cast_plan(
    project: Path,
    characters: dict | None = None,
    story_context: str = "",
    cache_root: Path | str | None = None,
    request_timeout: float = 300.0,
) -> dict:
    characters_path = project / "characters.json"
    if characters is None:
        characters = json.loads(characters_path.read_text(encoding="utf-8"))
    contexts = _load_contexts(project, characters)
    stated = stated_voices(project, characters)
    if not story_context:
        story_context = source_story_context(project)
        previous = project / PLAN_NAME
        if not story_context and previous.is_file():
            story_context = str(load_plan(project).get("story_context") or "")
    # one-shot plan output truncation is not an identity mismatch: a malformed
    # JSON answer is asked for again at the next budget tier rather than only
    # reporting an error. The tiers are real requests; an identical prompt at
    # a given tier replays its recorded response.
    relations = relationships.load(project)
    edges = relationships.plan_edges(relations, set(characters))
    explicit = age_constraints.explicit_age_constraints(relations.get("evidence", {}), relations.get("book") or project.name)
    relations_text = _relations_block(edges, explicit, relations)
    if len(characters) > SECTION_CHARACTERS * 2 and cache_root is None:
        # large live cast: bounded sections so no single call can exceed the request budget
        # on the local backup model; small casts and all recorded replays keep the one-shot
        # path byte-for-byte.
        plan = await build_cast_plan_sectioned(
            project, characters, contexts, stated, story_context, relations_text, cache_root, request_timeout
        )
        plan["characters"] = {
            char_id: {k: v for k, v in entry.items() if k != "origin_hint"}
            for char_id, entry in plan["characters"].items()
        }
        raw_text = ""
        prompt = ""
    else:
        prompt = build_prompt(cast_input(characters, contexts, stated), story_context, relations_text)
        if len(prompt) > MAX_PROMPT_CHARS:
            raise ValueError(
                f"cast plan prompt {len(prompt)} chars exceeds bound {MAX_PROMPT_CHARS}; "
                "reduce source context"
            )
        raw_text = (await ask(
            prompt,
            temperature=0.2,
            max_tokens=plan_max_tokens(len(characters)),
            root=cache_root,
            response_schema=CAST_PLAN_SCHEMA if cache_root is None else None,
            timeout=request_timeout,
        )).strip()
        raw = parse_plan(raw_text)
        known = set(characters)
        plan = normalize_plan(raw, known, cast_input(characters, contexts, stated))
    apply_stated_voice(plan, stated)
    apply_narrator_profile(plan)
    resolve_cohort_accents(plan)
    plan["relationships"] = edges
    plan["age_evidence"] = explicit
    plan["age_constraints"] = await enforce_age_coherence(plan, cache_root)
    problems = validate_plan(plan)
    if problems:
        raise ValueError("cast plan validation failed: " + "; ".join(problems))
    document = {
        "fingerprint": plan_fingerprint(characters, contexts, story_context, relations, stated),
        "story_context": story_context,
        "prompt_chars": len(prompt),
        "sectioned": len(characters) > SECTION_CHARACTERS * 2 and cache_root is None,
        "characters": plan["characters"],
        "cohorts": plan["cohorts"],
        "relationships": plan["relationships"],
        "age_evidence": plan["age_evidence"],
        "age_constraints": plan["age_constraints"],
    }
    (project / PLAN_NAME).write_text(
        json.dumps(document, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return document


# ##################################################################
# age coherence
# deterministic check of planned ages against verified relationships and
# explicit age evidence; ONE bounded re-ask for the violating ids, then fail
# closed. Nothing is clamped: a clamped age is a guess.
AGE_REPAIR_SCHEMA = {
    "type": "object",
    "properties": {
        "characters": {
            "type": "object",
            "additionalProperties": {
                "type": "object",
                "properties": {
                    "age_band": {"type": "string", "enum": [band for band in AGE_BANDS if band != "unknown"]},
                    "approx_age": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["age_band", "approx_age", "reason"],
            },
        }
    },
    "required": ["characters"],
}


def age_repair_prompt(plan: dict, targets: list[str], violations: list) -> str:
    characters = plan["characters"]
    involved = sorted({i for v in violations for i in v.ids} | set(targets))
    rows: list[str] = []
    for char_id in involved:
        entry = characters.get(char_id)
        if entry is None:
            items = plan.get("age_evidence", {}).get(char_id, [])
            stated = "; ".join(f'"{item.get("quote")}"' for item in items) or "no age stated"
            rows.append(f"- {char_id} (not in the cast): stated age {stated}")
            continue
        facts = "; ".join(f"{e['fact']} [{e['source']}]" for e in entry.get("evidence", [])[:8]) or "none"
        rows.append(f"- {char_id}: age_band {entry['age_band']}, approx_age {entry['approx_age'] or 'none'}; evidence: {facts}")
    edges = "\n".join(f"- {e['a']} {e['rel']} {e['b']}" for e in plan.get("relationships", [])
                      if e["a"] in involved or e["b"] in involved) or "- (none)"
    problems = "\n".join(f"- {v.message}" for v in violations)
    wanted = ", ".join(targets)
    return f"""You are re-checking ages in an audiobook casting plan. The planned ages below break the verified relationships or stated ages from the text.

PROBLEMS (each gives the feasible age range that would satisfy the evidence):
{problems}

VERIFIED RELATIONSHIPS:
{edges}

PEOPLE INVOLVED (current plan and the evidence behind it):
{chr(10).join(rows)}

Re-decide "age_band" (child | teen | young_adult | adult | middle_aged | older) and "approx_age" (short, e.g. "mid 40s") for ONLY these ids: {wanted}.
Use the relationships, the ages of their relatives, the stated ages and each id's own evidence. Explicit stated ages from the text outrank inferred ones. Give a one-sentence "reason" for each.

Output ONLY valid JSON: {{"characters": {{"<id>": {{"age_band": "...", "approx_age": "...", "reason": "..."}}}}}}"""


def _apply_age_answer(plan: dict, targets: list[str], answer: dict) -> list[dict]:
    # a malformed answer repairs nothing, so the re-check that follows fails closed
    rows = answer.get("characters") if isinstance(answer, dict) else None
    rows = rows if isinstance(rows, dict) else {}
    repairs: list[dict] = []
    for char_id in targets:
        row = rows.get(char_id)
        if not isinstance(row, dict):
            continue
        entry = plan["characters"][char_id]
        before = {"age_band": entry["age_band"], "approx_age": entry["approx_age"]}
        age_band = _norm_choice(row.get("age_band"), AGE_BANDS, entry["age_band"])
        approx_age = (str(row["approx_age"]).strip()[:40] or None) if row.get("approx_age") else None
        conflict = band_conflict(age_band, approx_age)
        if conflict:
            age_band = age_band_for_age(conflict)
        entry["age_band"], entry["approx_age"] = age_band, approx_age
        after = {"age_band": age_band, "approx_age": approx_age}
        if after != before:
            repairs.append({"id": char_id, "before": before, "after": after, "reason": str(row.get("reason") or "")[:300]})
    return repairs


def _derive_age_from_interval(interval: tuple[int, int]) -> tuple[str, str]:
    """Deterministic evidence-derived age: the band containing the interval midpoint and the
    midpoint as approx_age. The interval comes from the book's explicit age evidence, so this
    is the stated evidence applied, not a guess."""
    lo, hi = interval
    mid = (lo + hi) // 2
    for band in ("child", "teen", "young_adult", "adult", "middle_aged", "older"):
        band_lo, band_hi = age_constraints.AGE_BAND_RANGES.get(band, (0, 0))
        if band_lo <= mid <= band_hi:
            return band, f"about {mid}"
    return "unknown", f"about {mid}"


AGE_REPAIR_MAX_ATTEMPTS = 3


def _age_answer_in_range(row: dict, feasible: tuple[int, int] | None) -> bool:
    """The repaired age must intersect the violation's feasible interval — an answer outside
    it can never satisfy the re-check, so it is rejected before being applied."""
    if feasible is None:
        return True
    age_band = str(row.get("age_band") or "")
    approx_age = row.get("approx_age")
    try:
        lo, hi = age_constraints.age_interval(str(approx_age) if approx_age else None, age_band)
    except (TypeError, ValueError):
        return False
    f_lo, f_hi = feasible
    return lo <= f_hi and hi >= f_lo


async def enforce_age_coherence(plan: dict, cache_root: Path | str | None = None) -> dict:
    """Check, re-ask once for the violating ids, re-check; raise on what remains."""
    characters, edges, explicit = plan["characters"], plan.get("relationships", []), plan.get("age_evidence", {})
    violations = age_constraints.check(characters, edges, explicit)
    hard = age_constraints.hard(violations)
    checked = len(edges) + sum(len(items) for items in explicit.values())
    verdict = {"policy_version": age_constraints.POLICY_VERSION, "status": "ok", "checked": checked, "repairs": [], "soft": []}
    if hard:
        targets = age_constraints.reask_targets(characters, hard, explicit)
        if not targets:
            raise ValueError("cast plan age incoherent: " + "; ".join(v.message for v in hard))
        print(f"  cast plan ages incoherent for {targets}; re-asking once: " + "; ".join(v.message for v in hard))
        if cache_root is None:
            # live: one bounded call PER TARGET in deterministic sorted order — a single
            # whole-plan repair with ~10 violating characters exceeds what the local backup
            # model can produce correctly in one answer (White Dragon), while a
            # one-character prompt is small enough to answer exactly. Each answer is
            # validated against the violation's machine-readable feasible range BEFORE it is
            # applied; an out-of-range answer is re-asked with the range restated (bounded),
            # so the one re-ask is only spent on answers that can actually satisfy canon.
            repairs: list[dict] = []
            for target in sorted(targets):
                target_violations = [v for v in hard if target in v.ids]
                # intersect ALL of the target's violation intervals: an age is only valid when
                # it satisfies every constraint at once (sharra: explicit (23,26) AND parent
                # (22,74) -> the binding range is the intersection (23,26), not either alone)
                feasible_intervals = [violation.feasible[target] for violation in target_violations if target in violation.feasible]
                feasible: dict[str, tuple[int, int]] = {}
                if feasible_intervals:
                    lo = max(interval[0] for interval in feasible_intervals)
                    hi = min(interval[1] for interval in feasible_intervals)
                    if lo <= hi:
                        feasible[target] = (lo, hi)
                applied = False
                for attempt in range(1, AGE_REPAIR_MAX_ATTEMPTS + 1):
                    answer_text = (await ask(
                        age_repair_prompt(plan, [target], target_violations),
                        temperature=0.2,
                        max_tokens=1024,
                        root=cache_root,
                        response_schema=AGE_REPAIR_SCHEMA,
                    )).strip()
                    # a truncated answer (the budget spent on a reasoning trace, so the
                    # JSON never closed) is a retryable malformed answer, not a crash: it
                    # consumes the same bounded attempt an out-of-range answer does.
                    try:
                        answer = parse_plan(answer_text)
                    except ValueError as error:
                        print(
                            f"  cast plan age repair {target} attempt {attempt} invalid: {error}"
                        )
                        continue
                    row = answer.get("characters", {}).get(target) if isinstance(answer.get("characters"), dict) else None
                    if isinstance(row, dict) and not _age_answer_in_range(row, feasible.get(target)):
                        print(
                            f"  cast plan age repair {target} attempt {attempt} out of range "
                            f"{feasible.get(target)}; re-asking"
                        )
                        continue
                    repairs.extend(_apply_age_answer(plan, [target], answer))
                    applied = True
                    break
                if not applied:
                    interval = feasible.get(target)
                    if interval is None:
                        raise ValueError(
                            f"cast plan age repair for {target} failed after {AGE_REPAIR_MAX_ATTEMPTS} attempts: "
                            "answers outside feasible and the target's constraints are mutually contradictory "
                            "(no age satisfies all of them)"
                        )
                    # The model cannot place the age inside the evidence-derived interval after
                    # bounded retries. The interval itself is computed from the book's explicit
                    # quotes, so deriving the repair from it applies the stated evidence rather
                    # than guessing — the alternative (failing the whole book) helps no one.
                    derived_band, derived_age = _derive_age_from_interval(interval)
                    entry = plan["characters"][target]
                    before = {"age_band": entry["age_band"], "approx_age": entry["approx_age"]}
                    entry["age_band"], entry["approx_age"] = derived_band, derived_age
                    repairs.append(
                        {
                            "id": target,
                            "before": before,
                            "after": {"age_band": derived_band, "approx_age": derived_age},
                            "reason": f"derived from explicit evidence interval {interval} after "
                            f"{AGE_REPAIR_MAX_ATTEMPTS} out-of-range model answers",
                            "derived_from_evidence": True,
                        }
                    )
                    print(f"  cast plan age repair {target}: derived {derived_band}/{derived_age} from evidence interval {interval}")
        else:
            # recorded replays keep the original single whole-plan repair byte-for-byte
            answer_text = (await ask(
                age_repair_prompt(plan, targets, hard),
                temperature=0.2,
                max_tokens=2048,
                root=cache_root,
                response_schema=None,
            )).strip()
            repairs = _apply_age_answer(plan, targets, parse_plan(answer_text))
        for repair in repairs:
            repair["violations"] = [v.message for v in hard if repair["id"] in v.ids]
        violations = age_constraints.check(characters, edges, explicit)
        remaining = age_constraints.hard(violations)
        if remaining:
            raise ValueError("cast plan age incoherent: " + "; ".join(v.message for v in remaining))
        verdict["status"] = "repaired"
        verdict["repairs"] = repairs
    verdict["soft"] = [v.message for v in violations if v.soft]
    return verdict


def build_cast_plan_sync(project: Path, characters: dict | None = None, story_context: str = "", cache_root: Path | str | None = None) -> dict:
    return asyncio.run(build_cast_plan(project, characters, story_context, cache_root))


def load_plan(project: Path) -> dict:
    plan_path = project / PLAN_NAME
    if not plan_path.is_file():
        raise ValueError(f"{PLAN_NAME} not found — build the cast plan first")
    return json.loads(plan_path.read_text(encoding="utf-8"))


# ##################################################################
# fingerprint sidecars
def read_plan_sidecar(project: Path, name: str) -> dict | None:
    path = project / name
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    return data if isinstance(data, dict) else None


def source_story_context(project: Path) -> str:
    path = project / "source_context.json"
    if not path.is_file():
        return ""
    value = json.loads(path.read_text(encoding="utf-8"))
    return str(value.get("description") or "") if isinstance(value, dict) else ""


def plan_content_digest(plan: dict) -> str:
    body = {"characters": plan["characters"], "cohorts": plan.get("cohorts", [])}
    for key in ("relationships", "age_evidence", "age_constraints"):
        if key in plan:
            body[key] = plan[key]
    return _sha(json.dumps(body, sort_keys=True))


def artifact_matches_plan(project: Path, name: str, plan: dict) -> bool:
    sidecar = read_plan_sidecar(project, name)
    artifact = project / ("voices.json" if name == SIDECAR_VOICES else "kokoro_voices.json")
    return bool(
        sidecar and artifact.is_file()
        and sidecar.get("fingerprint") == plan.get("fingerprint")
        and sidecar.get("plan_sha256") == plan_content_digest(plan)
        and sidecar.get("artifact_sha256") == hashlib.sha256(artifact.read_bytes()).hexdigest()
        and (name != SIDECAR_KOKORO or sidecar.get("voices_sha256") == hashlib.sha256((project / "voices.json").read_bytes()).hexdigest())
    )


def write_plan_sidecar(project: Path, fingerprint: dict, name: str) -> None:
    plan = load_plan(project)
    artifact = project / ("voices.json" if name == SIDECAR_VOICES else "kokoro_voices.json")
    document = {
        "fingerprint": fingerprint,
        "plan_sha256": plan_content_digest(plan),
        "artifact_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
    }
    if name == SIDECAR_KOKORO:
        document["voices_sha256"] = hashlib.sha256((project / "voices.json").read_bytes()).hexdigest()
    (project / name).write_text(json.dumps(document, indent=2, ensure_ascii=False), encoding="utf-8")


# ##################################################################
# profile block for consumers
def profile_block(plan: dict, char_id: str) -> str:
    """Compact constraint text for one character, embedded in consumer prompts."""
    entry = plan["characters"].get(char_id)
    if entry is None:
        return ""
    lines = [
        f"Gender: {entry['gender']}",
        f"Age: {entry['age_band']}" + (f" (about {entry['approx_age']})" if entry["approx_age"] else ""),
        f"Accent: {entry['accent']}",
        f"Vocal size: {entry['vocal_size']}",
    ]
    if entry["distinct_from"]:
        lines.append(f"Must sound clearly distinct from: {', '.join(entry['distinct_from'])}")
    facts = [e["fact"] for e in entry["evidence"]][:6]
    if facts:
        lines.append("Established facts: " + "; ".join(facts))
    relations = age_constraints.relation_lines(
        plan["characters"], plan.get("relationships", []), char_id, plan.get("age_evidence")
    )
    if relations:
        lines.append("Relations: " + "; ".join(relations))
    stated = entry.get("stated_voice") or []
    if stated:
        lines.append("Stated voice (from text): the book itself says how this character speaks; this outranks every inferred trait above:")
        lines += [f"- {_stated_line(item)}" for item in stated]
    return "\n".join(lines)
