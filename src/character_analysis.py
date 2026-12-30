import asyncio
import json
from collections.abc import Awaitable, Callable
from pathlib import Path

from src import relationships, role_aliases, voice_evidence
from src.data_recovery import (
    DataIssue,
    OperationalError,
    RecoveryLedger,
    bounded,
    is_data_error,
)
from src.llm import ask

STAGE = "characters"
RAW_CAST_NAME = "characters.raw.json"
VOICE_EVIDENCE_AUDIT = "voice_evidence.json"
CHAPTER_WINDOW = 15000
DEFAULT_NARRATOR = {"name": "Narrator", "bio": "A clear, neutral audiobook narrator."}


# ##################################################################
# parse json response
# extract json from claude response handling markdown code blocks and preamble
def parse_json_response(text: str) -> dict:
    parsed = _extract_json(text)
    return {"characters": {}} if parsed is None else parsed


def _extract_json(text: str) -> object | None:
    text = text.strip()
    if not text:
        return None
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
    if not text or not text.startswith("{"):
        return None
    try:
        return json.loads(text)
    except (json.JSONDecodeError, RecursionError):
        return None


# ##################################################################
# parse json response strict
# same extraction as parse_json_response but a response that holds no JSON object is a typed DataIssue instead of a silent empty result
def parse_json_response_strict(text: str) -> dict:
    if not isinstance(text, str) or not text.strip():
        raise DataIssue("model_response_empty", "model returned an empty response")
    parsed = _extract_json(text)
    if parsed is None:
        raise DataIssue(
            "model_json_unparseable", "model response contains no parseable JSON object", {"response": bounded(text)}
        )
    if not isinstance(parsed, dict):
        raise DataIssue("model_json_not_object", "model JSON is not an object", {"response": bounded(text)})
    return parsed


# ##################################################################
# ask until usable
# one malformed reply must not cost a whole chapter its cast (Skies of Pern lost
# four of eight sections to single bad windows): the same question is asked again
# a bounded number of times, and only a persistent data problem is raised
ANALYSIS_ATTEMPTS = 5


async def ask_until_usable(
    query: Callable[[str], Awaitable[str]], prompt: str, parse: Callable[[str], dict], attempts: int = ANALYSIS_ATTEMPTS
) -> dict:
    request = prompt
    for attempt in range(1, attempts + 1):
        try:
            return parse(await query(request))
        except DataIssue as issue:
            if attempt == attempts:
                raise
            print(f"  character analysis reply {attempt} unusable ({issue.code}); re-asking", flush=True)
            request = f"{prompt}\n\nYour previous reply was not one valid JSON object. Reply with the complete, valid JSON object only."
    raise AssertionError("unreachable")


# ##################################################################
# query haiku
# send a prompt to the LLM (concurrency is bounded inside src.llm.ask)
async def query_haiku(prompt: str, cache_root: Path | str | None = None) -> str:
    if cache_root is not None:
        # tests replay recorded real answers; production never passes a root
        from src.casting_llm import ask_cached_async

        return (await ask_cached_async(prompt, root=cache_root)).strip()
    return (await ask(prompt)).strip()


# ##################################################################
# analyze chapter
# extract character information from a single chapter
async def analyze_chapter(
    chapter_path: Path, chapter_num: int, established_characters: str = "", cache_root: Path | str | None = None
) -> dict:
    text = chapter_path.read_text(encoding="utf-8")
    if not text.strip():
        raise DataIssue("chapter_empty", f"chapter has no text: {chapter_path.name}")
    # No silent truncation: an overlarge chapter is analysed in consecutive windows and merged.
    windows = [text[i : i + CHAPTER_WINDOW] for i in range(0, len(text), CHAPTER_WINDOW)] or [""]
    results = [await _analyze_text(window, chapter_num, established_characters, cache_root) for window in windows]
    # Each window's relations/evidence are verified against the whole chapter, so a
    # quote that straddles a window boundary still matches the source literally.
    verified = [relationships.verify_chapter(result, text, chapter_path.name) for result in results]
    characters = results[0].get("characters", {}) if len(results) == 1 else merge_character_info(results)
    voice_ev = [item for r in results for item in (r.get("voice_evidence") or [])]
    return {
        "characters": characters,
        "voice_evidence": voice_ev,
        "relationships": {
            "relations": [item for found in verified for item in found["relations"]],
            "evidence": [item for found in verified for item in found["evidence"]],
            "mentioned": {k: v for found in verified for k, v in found["mentioned"].items()},
            "rejected": [{**item, "chapter": chapter_path.name} for found in verified for item in found["rejected"]],
        },
    }


async def _analyze_text(
    text: str, chapter_num: int, established_characters: str, cache_root: Path | str | None = None
) -> dict:
    prompt = f"""Analyze this chapter and identify characters who speak or have internal monologue.

For each speaking character, extract TWO SEPARATE descriptions: how they SOUND (voice) and how they LOOK (look).

VOICE — ALWAYS include nationality/region and a specific age if there are ANY contextual clues (setting, era, vocabulary, place names, period detail) — these are the most important signals for voice. Do not default to "young" or "American" without evidence.
- Gender (from pronouns or descriptions)
- Age — be specific where possible (e.g. "early 30s", "around 50"). Only use "young/middle-aged/elderly" if no clue. War setting alone does NOT mean young.
- Nationality / regional accent (REQUIRED if any contextual evidence exists — WWI British, South African, Egyptian, Australian, etc. Use period and setting cues, not just accent words.)
- Physical build (large, small, thin, heavy, etc.)
- SPEAKING voice/speech patterns (gruff, soft, educated, crude, accent, lisping, etc.). If the text describes the character's singing voice or musicianship, record it as "sings: ..." in a separate clause; it is not their speaking voice.
- Distinctive physical traits affecting voice (old, frail, booming, wheezing, etc.)

LOOK — harvest EVERY visual detail the text states or directly describes about the character's appearance, exhaustively:
- Hair (color, length, style), eyes (color, shape), face (shape, features, marks, scars, beard)
- Height, build, posture, how they move
- Clothing and its colors, gear, jewelry — exactly as described
- Apparent age as a viewer would see it
- Distinguishing marks a viewer would notice
- Species: state it explicitly (e.g. "ordinary human", "dragon"). NEVER invent animal/dragon/monster features for a character the text describes as a person — humans in the text are plain humans, even in fantasy settings where they bond with dragons.
- Use PLAIN UNIVERSAL visual language. NO in-world proper nouns or setting jargon in the look field — an image generator does not know what "Pernese", "Weyr", or "candidate" means and will guess (badly). Translate into concrete visuals: "boy in a plain white robe", never "Pernese candidate".
- If the text gives NO visual details for a character, say "no visual details given" — do NOT invent an appearance.

{voice_evidence.PROMPT_SECTION}

Return ONLY valid JSON:
{{
  "characters": {{
    "character_id": {{
      "name": "Display Name",
      "voice": "Physical and voice description only",
      "look": "Every visual detail the text gives, or 'no visual details given'"
    }}
  }},
  "mentioned": {{
    "person_id": {{"name": "Display Name"}}
  }},
  "relations": [
    {{"subject": "person_id", "relation": "parent_of", "object": "person_id", "quote": "exact words copied from the text"}}
  ],
  "evidence": [
    {{"subject": "person_id", "kind": "age", "fact": "the stated age, e.g. 'not yet fifteen'", "quote": "exact words copied from the text"}}
  ],
  "voice_evidence": {voice_evidence.PROMPT_SHAPE}
}}

Rules:
- Include ONLY characters who actually speak (quoted dialogue) or have internal monologue
- Do NOT include characters who are merely mentioned
- Character IDs: lowercase with underscores (e.g., "jean_tannen")
- Established canonical identities (reuse these exact IDs whenever the person is the same): {established_characters or "(none yet)"}
- voice must focus on VOICE generation; look must focus on what a viewer SEES
- EXCLUDE from both: plot roles, story function, relationships to other characters, emotional descriptions
- EXCEPT: upbringing, origin region, household and shared-place evidence is VOICE evidence — always KEEP explicit statements of where a character grew up, was raised, or lives, and household/family origin (e.g. "grew up in South London", "raised in the same household as siblings", "born in Naples, moved to Chicago"). "Relationships" means story dynamics, never this origin/upbringing evidence.
- NO cross-character references (don't mention other characters in the descriptions); describe shared upbringing as a property of the character, not of the other character ("raised in a New Orleans household", not "X's brother")
- RELATIONSHIPS go ONLY in "relations", never in voice or look. List a relation only when this chapter's text states it explicitly; never guess one from tone or proximity. "relation" is exactly one of: parent_of, sibling_of, spouse_of, grandparent_of, aunt_uncle_of, mentor_of, fosterer_of, employer_of. The subject holds the relation to the object ("X parent_of Y" means X is Y's mother or father; a child is written as the object of parent_of).
- Every relation needs "quote": words copied EXACTLY from the chapter text that state it and name, or clearly refer to (her/his/my), both people.
- People who appear in a relation but do not speak in this chapter go in "mentioned" (id and name), never in "characters". Reuse established ids for them too.
- "evidence" lists only explicit statements of a person's AGE in this chapter (kind "age"), each with the age in "fact" and the exact "quote" it comes from. Use [] when the text states no age.

Chapter {chapter_num} text:
{text}"""

    return await ask_until_usable(lambda request: query_haiku(request, cache_root), prompt, _parse_analysis)


def _parse_analysis(response: str) -> dict:
    parsed = parse_json_response_strict(response)
    if not isinstance(parsed.get("characters", {}), dict):
        raise DataIssue(
            "model_characters_not_object", "model 'characters' is not an object", {"response": bounded(response)}
        )
    if not isinstance(parsed.get("voice_evidence", []), list):
        # an unusable evidence list is dropped (and logged by the verifier), never guessed at
        parsed["voice_evidence"] = []
    return parsed


# ##################################################################
# merge character info
# combine character info from multiple chapters
def merge_character_info(all_chars: list[dict], ledger: RecoveryLedger | None = None) -> dict:
    merged = {}
    for chapter_index, chapter_chars in enumerate(all_chars):
        entries = chapter_chars.get("characters", {}) if isinstance(chapter_chars, dict) else None
        if not isinstance(entries, dict):
            _warn(
                ledger,
                f"chapter-result-{chapter_index}",
                "chapter_result_malformed",
                "chapter analysis result is not an object with a characters object",
                {"value": bounded(chapter_chars)},
            )
            continue
        for char_id, info in entries.items():
            item = f"chapter-result-{chapter_index}:{bounded(char_id, 80)}"
            if not isinstance(char_id, str) or not char_id.strip() or not isinstance(info, dict):
                _warn(
                    ledger,
                    item,
                    "character_entry_malformed",
                    "character entry has an empty/non-text id or a non-object body",
                    {"id": bounded(char_id), "entry": bounded(info)},
                )
                continue
            # "details" is the legacy single-field shape; "voice"+"look" is the
            # current two-field shape (sound vs appearance kept separate so the
            # movie side never has to mine voice notes for visual facts).
            voice = info.get("voice", info.get("details", info.get("bio", "")))
            look = info.get("look", "")
            name = info.get("name", char_id)
            if not all(isinstance(v, str) for v in (voice, look, name)):
                _warn(
                    ledger,
                    item,
                    "character_field_not_text",
                    "character voice/look/name must be text; entry quarantined, nothing invented",
                    {"entry": bounded(info)},
                )
                continue
            if char_id not in merged:
                merged[char_id] = {"name": name, "bio": voice, "look": look}
            else:
                if voice and voice not in merged[char_id]["bio"]:
                    merged[char_id]["bio"] += " " + voice
                if look and look not in merged[char_id].get("look", ""):
                    merged[char_id]["look"] = (merged[char_id].get("look", "") + " " + look).strip()
            # Per-character "voice_evidence" in a chapter result is raw model
            # output, exactly like the top-level list: it must never enter the
            # cast unverified (it carries no chapter/kind provenance and can
            # use aspects the gate rejects). It is collected separately by
            # _raw_voice_items and only survives via attach_voice_evidence.
    return merged


# ##################################################################
# raw voice items
# every voice-evidence proposal of one chapter result, wherever the model
# nested it: the prompted top-level list plus any per-character lists
def _raw_voice_items(result: dict) -> list:
    items: list = []
    if isinstance(result.get("voice_evidence"), list):
        items.extend(result["voice_evidence"])
    entries = result.get("characters")
    if isinstance(entries, dict):
        for info in entries.values():
            if isinstance(info, dict) and isinstance(info.get("voice_evidence"), list):
                items.extend(info["voice_evidence"])
    return items


# ##################################################################
# merge relationship info
# the verified relations/evidence/mentioned of every analysed chapter as one relationships document;
# every rejected or contradicting item is recorded, never guessed at
def merge_relationship_info(all_chars: list[dict], book: str, ledger: RecoveryLedger | None = None) -> dict:
    found = [r.get("relationships") for r in all_chars if isinstance(r, dict) and isinstance(r.get("relationships"), dict)]
    document, issues = relationships.merge(found, book)
    _record_relationship_issues(ledger, issues)
    return document


def _record_relationship_issues(ledger: RecoveryLedger | None, issues: list[dict]) -> None:
    for index, issue in enumerate(issues):
        chapter = issue.get("chapter", "")
        _warn(
            ledger,
            f"relationship-{chapter}-{index}" if chapter else f"relationship-{index}",
            issue["code"],
            "relationship or evidence item failed deterministic verification; it is not used",
            {"item": bounded(issue.get("item"))},
        )


def _warn(ledger: RecoveryLedger | None, item: str, code: str, message: str, evidence: dict | None = None) -> None:
    if ledger is not None:
        ledger.record(STAGE, item, code, message, severity="quarantine", evidence=evidence)


# ##################################################################
# normalize for comparison
# strip accents and common prefixes for duplicate detection
def normalize_for_comparison(char_id: str) -> str:
    import unicodedata

    normalized = unicodedata.normalize("NFKD", char_id)
    normalized = "".join(c for c in normalized if not unicodedata.combining(c))
    normalized = normalized.lower()
    for prefix in ["the_", "don_", "dona_", "doña_"]:
        normalized = normalized.removeprefix(prefix)
    return normalized


# ##################################################################
# has obvious duplicates
# check if there are obvious duplicate patterns remaining
def has_obvious_duplicates(characters: dict) -> bool:
    char_ids = list(characters.keys())
    normalized_map = {}
    for char_id in char_ids:
        norm = normalize_for_comparison(char_id)
        if norm in normalized_map:
            return True
        normalized_map[norm] = char_id
    for i, id1 in enumerate(char_ids):
        for id2 in char_ids[i + 1 :]:
            if (id1 in id2 or id2 in id1) and id1 != "narrator" and id2 != "narrator":
                return True
    return False


# ##################################################################
# deduplicate characters
# use sonnet to identify and merge duplicate character entries in one call
async def deduplicate_characters(
    characters: dict, ledger: RecoveryLedger | None = None, cache_root: Path | str | None = None
) -> dict:
    return apply_dedup_groups(characters, await dedup_groups(characters, ledger, cache_root), ledger)


# ##################################################################
# dedup groups
# the model's same-person groups for a cast; a malformed answer is recorded and yields no groups
async def dedup_groups(characters: dict, ledger: RecoveryLedger | None = None, cache_root: Path | str | None = None) -> list:
    if len(characters) <= 1:
        return []
    char_ids = list(characters.keys())
    char_summary = []
    for char_id in char_ids:
        info = characters[char_id]
        char_summary.append(f"{char_id}: {info['name']}")
    char_list = "\n".join(char_summary)
    prompt = f"""Deduplicate these character entries. Some refer to the SAME person under different names.

Character IDs and names:
{char_list}

MERGE THESE (same person, different names):
- Accent variations: "dona_sofia" = "doña_sofia"
- Title variations: "don_salvara" = "don_lorenzo_salvara" = "lorenzo"
- Article variations: "gray_king" = "the_gray_king"
- Name parts: "jean" = "jean_tannen", "calo" = "calo_sanza"
- Role names: "thiefmaker" = "the_thiefmaker"
- Character aliases/disguises should be merged with the real person

DO NOT MERGE (different people):
- Twins are DIFFERENT people (e.g., calo_sanza and galdo_sanza are separate)
- Sisters are DIFFERENT people (e.g., cheryn and raiza)
- Never create combined entries like "calo_and_galdo"

Return ONLY valid JSON:
{{
  "groups": [
    ["id1", "id2"],
    ["id3", "id4", "id5"]
  ]
}}

Each group = same person. IDs not in any group stay as singles."""

    response = await query_haiku(prompt, cache_root)
    try:
        result = parse_json_response_strict(response)
        groups = result.get("groups", [])
        if not isinstance(groups, list):
            raise DataIssue("dedup_groups_not_list", "dedup 'groups' is not a list", {"response": bounded(response)})
    except (DataIssue, ValueError, TypeError, AttributeError) as error:
        # No merge is ever guessed: unmerged characters are kept and the issue is recorded.
        _warn(
            ledger,
            "deduplicate",
            getattr(error, "code", "dedup_response_malformed"),
            str(error),
            {"response": bounded(response)},
        )
        return []
    return groups


MAX_DEDUP_GROUP = 4  # a person may appear under a few spellings; more is a bad answer


def _same_display_name(characters: dict, ids: list[str]) -> bool:
    """True when every id in the group carries the SAME display name.

    The size bound exists so a broad answer cannot swallow DISTINCT characters. It is
    not evidence against a group whose members all share one display name: the
    chapter analysis minted several ids for one person (Weyrs: "F'lar" arrived as
    f_lar, f'lar, flar, fhar and f'lar_weyrleader — five ids, one name, one person),
    and refusing that group sent five separately cloned voices for one character
    into the render, where the pronunciation lexicon correctly failed closed.
    A single shared display name IS the text evidence that these are one person;
    anything less keeps the bound.
    """
    names = set()
    for char_id in ids:
        info = characters.get(char_id)
        name = info.get("name") if isinstance(info, dict) else None
        if not isinstance(name, str) or not name.strip():
            return False
        names.add(name.strip())
    return len(names) == 1


# ##################################################################
# apply dedup groups
# merges only well-formed, unambiguous groups of known ids; malformed, unknown or overlapping groups are quarantined and never guessed at
def apply_dedup_groups(characters: dict, groups: list, ledger: RecoveryLedger | None = None) -> dict:
    if not groups:
        return characters
    return apply_canonical_map(characters, dedup_canonical_map(characters, groups, ledger), ledger)


# ##################################################################
# dedup canonical map
# validated same-person groups as {member_id: canonical_id}; the one place a merge decision is made,
# so characters and relationships are rewritten through the same map
def dedup_canonical_map(characters: dict, groups: list, ledger: RecoveryLedger | None = None) -> dict[str, str]:
    id_to_canonical: dict[str, str] = {}
    claimed: dict[str, int] = {}
    for group_index, group in enumerate(groups):
        if not isinstance(group, list) or not all(isinstance(g, str) for g in group):
            _warn(
                ledger,
                f"dedup-group-{group_index}",
                "dedup_group_malformed",
                "dedup group is not a list of text ids; skipped",
                {"group": bounded(group)},
            )
            continue
        valid_ids = [g for g in dict.fromkeys(group) if g in characters]
        unknown = [g for g in group if g not in characters]
        if unknown:
            _warn(
                ledger,
                f"dedup-group-{group_index}",
                "dedup_unknown_ids",
                "dedup group names ids that are not characters; they are ignored",
                {"unknown": [bounded(u, 80) for u in unknown]},
            )
        if len(valid_ids) < 2:
            continue
        if len(valid_ids) > MAX_DEDUP_GROUP and not _same_display_name(characters, valid_ids):
            _warn(
                ledger,
                f"dedup-group-{group_index}",
                "dedup_group_too_broad",
                f"dedup group names {len(valid_ids)} identities; a same-person group that large is "
                "an over-broad answer that would swallow distinct characters, so it is not merged",
                {"group": [bounded(g, 80) for g in valid_ids]},
            )
            continue
        if any(g in claimed for g in valid_ids):
            _warn(
                ledger,
                f"dedup-group-{group_index}",
                "dedup_group_ambiguous",
                "dedup group overlaps an earlier group (ambiguous identity); not merged",
                {"group": [bounded(g, 80) for g in valid_ids]},
            )
            continue
        for g in valid_ids:
            claimed[g] = group_index
        canonical = max(valid_ids, key=len)
        for char_id in valid_ids:
            id_to_canonical[char_id] = canonical
    return id_to_canonical


# ##################################################################
# apply canonical map
# merge characters that share a canonical id (bios/looks unioned, longest name kept)
def apply_canonical_map(characters: dict, id_to_canonical: dict[str, str], ledger: RecoveryLedger | None = None) -> dict:
    deduplicated = {}
    for char_id, info in characters.items():
        canonical_id = id_to_canonical.get(char_id, char_id)
        if info.get("voice_evidence"):
            # verified voice statements follow the person into the merged identity
            evidence = voice_evidence.merge(
                (deduplicated.get(canonical_id) or {}).get("voice_evidence"), info["voice_evidence"]
            )
        else:
            evidence = (deduplicated.get(canonical_id) or {}).get("voice_evidence")
        if canonical_id not in deduplicated:
            deduplicated[canonical_id] = {"name": info["name"], "bio": info["bio"], "look": info.get("look", "")}
            if evidence:
                deduplicated[canonical_id]["voice_evidence"] = evidence
        else:
            if evidence:
                deduplicated[canonical_id]["voice_evidence"] = evidence
            existing_bio = deduplicated[canonical_id]["bio"]
            new_bio = info["bio"]
            if new_bio not in existing_bio:
                deduplicated[canonical_id]["bio"] += " " + new_bio
            new_look = info.get("look", "")
            if new_look and new_look not in deduplicated[canonical_id].get("look", ""):
                deduplicated[canonical_id]["look"] = (
                    deduplicated[canonical_id].get("look", "") + " " + new_look
                ).strip()
            if len(info["name"]) > len(deduplicated[canonical_id]["name"]):
                deduplicated[canonical_id]["name"] = info["name"]
    deduplicated = post_process_dedup(deduplicated, ledger)
    return deduplicated


# ##################################################################
# post process dedup
# fix common issues the llm misses
def post_process_dedup(characters: dict, ledger: RecoveryLedger | None = None) -> dict:
    # No book-specific or global alias table exists: identity merges come only from validated groups.
    result = dict(characters)
    invalid_merged = ["calo_and_galdo", "the_sanza_twins", "sanza_twins", "berangias_twins"]
    for invalid in invalid_merged:
        if invalid in result:
            _warn(
                ledger,
                f"combined-entry:{invalid}",
                "combined_character_entry_removed",
                "combined multi-person entry removed; individual entries are kept",
                {"entry": bounded(result[invalid])},
            )
            del result[invalid]
    return result


# ##################################################################
# create narrator entry
# generate narrator character based on book metadata and tone
async def create_narrator_entry(
    title: str, author: str, sample_text: str, ledger: RecoveryLedger | None = None,
    cache_root: Path | str | None = None,
) -> dict:
    prompt = f"""Based on this book's title, author, and sample text, describe the ideal narrator.

Book: "{title}" by {author}

Sample text:
{sample_text[:3000]}

The narrator should have:
- Clarity and authority as a foundation
- A tone that matches the book's mood and genre
- Subtle personality influenced by what we know about the author or story

Return ONLY valid JSON:
{{
  "name": "Narrator",
  "bio": "A detailed description of the narrator's voice, tone, and personality for this specific book"
}}"""

    response = await query_haiku(prompt, cache_root)
    try:
        entry = parse_json_response_strict(response)
        if not isinstance(entry.get("name"), str) or not isinstance(entry.get("bio"), str) or not entry["bio"].strip():
            raise DataIssue(
                "narrator_entry_malformed", "narrator entry lacks text name/bio", {"response": bounded(response)}
            )
        return {"name": entry["name"], "bio": entry["bio"]}
    except (DataIssue, ValueError, TypeError, AttributeError) as error:
        _warn(
            ledger,
            "narrator",
            getattr(error, "code", "narrator_entry_malformed"),
            str(error),
            {"response": bounded(response)},
        )
        return dict(DEFAULT_NARRATOR)


# ##################################################################
# analyze characters
# main entry point to analyze all chapters and produce characters.json
async def analyze_characters(
    output_dir: Path, title: str, author: str, cache_root: Path | str | None = None
) -> Path:
    chapters_dir = output_dir / "chapters"
    characters_path = output_dir / "characters.json"
    if characters_path.exists():
        return characters_path
    chapter_files = sorted(chapters_dir.glob("*.txt"))
    if not chapter_files:
        raise OperationalError("no_chapters", f"no chapter files found in {chapters_dir}")
    sample_text = ""
    targets: list[tuple[int, Path]] = []
    for i, chapter_path in enumerate(chapter_files):
        if chapter_path.name == "00-intro.txt":
            continue
        if not sample_text:
            try:
                sample_text = chapter_path.read_text(encoding="utf-8")[:3000]
            except UnicodeDecodeError as error:
                RecoveryLedger(output_dir).record_error(
                    STAGE, chapter_path.name, error, severity="warning", evidence={"role": "narrator sample"}
                )
        targets.append((i, chapter_path))
    print(f"Analyzing {len(targets)} chapters in parallel...")
    ledger = RecoveryLedger(output_dir)
    from src.series_voices import established_cast, established_identities

    established = established_identities(output_dir)

    async def one(index: int, path: Path) -> dict | None:
        # Only data problems quarantine the chapter; infrastructure errors propagate fail-closed.
        try:
            return await analyze_chapter(path, index, established, cache_root)
        except Exception as error:
            if not is_data_error(error):
                raise
            ledger.record_error(STAGE, path.name, error, checkpoint={"chapter_index": index, "chapter": path.name})
            return None

    results = await asyncio.gather(*(one(i, p) for i, p in targets))
    all_chars = [r for r in results if r is not None]
    merged = merge_character_info(all_chars, ledger)
    print(f"Raw merge: {len(merged)} characters")
    attach_voice_evidence(
        output_dir,
        merged,
        [(path, _raw_voice_items(result)) for (_, path), result in zip(targets, results) if result is not None],
        established_cast(output_dir),
    )
    # Persist the pre-dedup cast BEFORE any merge decision: dedup is a model
    # judgement, and a destructive one must never be the only surviving record
    # of the chapter analysis (Dragonsinger lost every protagonist when an
    # over-broad group swallowed them). The raw file is evidence, not an input.
    (output_dir / RAW_CAST_NAME).write_text(
        json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    found_relationships = merge_relationship_info(all_chars, output_dir.name, ledger)
    print("Deduplicating with Sonnet...")
    groups = await dedup_groups(merged, ledger, cache_root)
    id_to_canonical = dedup_canonical_map(merged, groups, ledger) if groups else {}
    deduplicated = apply_canonical_map(merged, id_to_canonical, ledger) if groups else merged
    print(f"After dedup: {len(deduplicated)} characters")
    narrator_info = await create_narrator_entry(title, author, sample_text, ledger, cache_root)
    deduplicated["narrator"] = narrator_info
    merged = deduplicated
    # relationships are rewritten through the same canonical map as the cast, and
    # persisted before characters.json: a characters.json on disk means step 2 finished
    found_relationships, issues = relationships.remap(found_relationships, id_to_canonical, merged)
    _record_relationship_issues(ledger, issues)
    relationships.write(output_dir, found_relationships)
    role_aliases.write(output_dir, role_aliases.build(found_relationships, role_aliases.genders_from(merged)))
    print(f"Relationships: {len(found_relationships['edges'])} verified edges")
    characters_path.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    from src.series_bio import record_book

    record_book(output_dir, merged)
    return characters_path


# ##################################################################
# attach voice evidence
# verify every proposed speaking-voice statement against its own chapter text
# and the whole book's cast (plus the series' established identities), attach
# the survivors to their character with {book, chapter, quote, kind}
# provenance, and log every dropped item with its reason in voice_evidence.json
def attach_voice_evidence(
    output_dir: Path,
    characters: dict,
    chapter_items: list[tuple[Path, object]],
    established: dict | None = None,
) -> dict:
    cast = {
        char_id: [str(info.get("name") or char_id), *(info.get("aliases") or [])]
        for char_id, info in characters.items()
        if isinstance(info, dict) and char_id != "narrator"
    }
    audit: dict = {"format": "voice-evidence-audit-v1", "book": output_dir.name, "chapters": {}}
    for path, raw_items in chapter_items:
        text = path.read_text(encoding="utf-8")
        kept, dropped = voice_evidence.verify_items(text, raw_items, path.stem, cast, established)
        for char_id, items in kept.items():
            stamped = [{**item, "book": output_dir.name} for item in items]
            characters[char_id]["voice_evidence"] = voice_evidence.merge(
                characters[char_id].get("voice_evidence"), stamped
            )
        for drop in dropped:
            print(f"  voice evidence dropped ({drop['reason']}) in {path.stem}: {bounded(drop['item'], 160)}")
        audit["chapters"][path.stem] = {
            "kept": {char_id: [i["quote"] for i in items] for char_id, items in kept.items()},
            "dropped": [{"reason": d["reason"], "item": d["item"]} for d in dropped],
        }
    (output_dir / VOICE_EVIDENCE_AUDIT).write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return audit


# ##################################################################
# backfill voice evidence
# a production analysed before voice evidence existed: one voice-only pass per
# chapter over the EXISTING cast ids (the cast itself is not re-derived), the
# same verifier, then the series biography. Changing characters.json makes the
# cast plan stale, so the normal fingerprint rules decide what is redesigned.
async def backfill_voice_evidence(output_dir: Path, cache_root: Path | str | None = None) -> dict:
    from src.series_bio import record_book
    from src.series_voices import established_cast

    characters_path = output_dir / "characters.json"
    characters = json.loads(characters_path.read_text(encoding="utf-8"))
    roster = ", ".join(
        f"{cid} ({info.get('name', cid)})" for cid, info in sorted(characters.items()) if isinstance(info, dict) and cid != "narrator"
    )
    chapters = [p for p in sorted((output_dir / "chapters").glob("*.txt")) if p.name != "00-intro.txt"]

    async def one(path: Path) -> tuple[Path, object]:
        text = path.read_text(encoding="utf-8")
        found: list = []
        for start in range(0, len(text), CHAPTER_WINDOW):
            prompt = (
                f"Characters of this book (use these exact ids): {roster}\n\n{voice_evidence.PROMPT_SECTION}\n\n"
                f'Return ONLY valid JSON: {{"voice_evidence": {voice_evidence.PROMPT_SHAPE}}}\n\nChapter text:\n'
                + text[start : start + CHAPTER_WINDOW]
            )
            response = await query_haiku(prompt, cache_root)
            parsed = _extract_json(response)
            items = parsed.get("voice_evidence") if isinstance(parsed, dict) else None
            found += items if isinstance(items, list) else []
        return path, found

    chapter_items = await asyncio.gather(*(one(p) for p in chapters))
    for info in characters.values():
        if isinstance(info, dict):
            info.pop("voice_evidence", None)
    audit = attach_voice_evidence(output_dir, characters, list(chapter_items), established_cast(output_dir))
    characters_path.write_text(json.dumps(characters, indent=2), encoding="utf-8")
    record_book(output_dir, characters)
    return audit


# ##################################################################
# analyze characters sync
# synchronous wrapper for analyze_characters
def analyze_characters_sync(
    output_dir: Path, title: str, author: str, cache_root: Path | str | None = None
) -> Path:
    return asyncio.run(analyze_characters(output_dir, title, author, cache_root))
