import json
import re
from pathlib import Path

from src.age_constraints import AGE_BAND_RANGES, parse_age_text
from src.casting_llm import ask_cached_async
from src.voice_evidence import register_violations

SYSTEM_PROMPT = """You convert character biographies into terse acoustic voice descriptions for the qwen3-tts voice-design model.

Rules from the qwen3-tts documentation:
- 1 to 3 sentences, ideally 15-40 words total.
- Describe ACOUSTIC qualities only: gender, age, pitch, timbre, accent, pace, emotion, distinctive vocal traits.
- DO NOT include personality, biography, plot role, relationships, philosophy, what they say, or their background story.
- Be specific: "deep", "crisp", "fast-paced", "soft and breathy" — NOT "nice", "sophisticated".
- Combine multiple dimensions: gender + age + accent + pitch + timbre + pace.
- AVOID conflicting attributes (e.g. "high-pitched deep bass" — pick one).
- No celebrity names.
- English text only. The output speech may be in any language but the instruct text must be English.
- Never derive pitch, accent or timbre from race or ethnicity.

When a CASTING PLAN PROFILE is supplied it is authoritative: the description
MUST state the profile's gender, age band and accent (a profile "unknown"
field is freedom — omit it, never invent a value).

You will be given one character's bio at a time. Reply with ONLY the acoustic description — no preamble, no quotes, no explanation. Just the description text."""

# Deterministic profile→acoustic-keyword expectations: a description that
# contradicts the persisted plan (wrong gender words, wrong accent words,
# conflicting age cues) is repaired by re-asking once with the contradiction
# named; a still-contradicting description fails closed.
_GENDER_WORDS = {
    "male": {"male", "masculine", "gentleman"},
    "female": {"female", "feminine", "lady"},
}
# Stated positively (plan gender MUST appear) — substring traps like
# "woman"/"man" inside other words are checked word-boundary-wise below.
_GENDER_POSITIVE = {
    "male": ("male", "man", "masculine", "gentleman", "fellow", "he"),
    "female": ("female", "woman", "feminine", "lady", "she"),
}
_AGE_CUES = {
    "child": ("child", "young child", "kid", "girl's", "boy's"),
    "teen": ("teenage", "teen", "teens", "adolescent", "youthful", "young"),
    "young_adult": ("young adult", "twenties", "early thirties", "youthful", "young"),
    "adult": ("adult", "thirties", "forties"),
    "middle_aged": ("middle-aged", "middle aged", "fifties", "forties"),
    "older": ("older", "elderly", "sixties", "seventies", "old man", "old woman"),
}
_ACCENT_HINTS = {
    "british": ("british", "rp", "london", "scottish", "welsh", "irish", "uk"),
    "american": ("american", "midwest", "californian", "new york"),
    "spanish": ("spanish", "castilian"),
    "french": ("french", "parisian"),
    "italian": ("italian",),
    "australian": ("australian", "aussie"),
    "indian": ("indian", "hindi"),
}


# ##################################################################
# deterministic check
# returns the list of contradictions between a description and a plan profile
def _mentions(text_lower: str, word: str) -> bool:
    return re.search(rf"\b{re.escape(word)}\b", text_lower) is not None


# an accent named as a CONTRAST describes who the character is NOT: "her American
# identity remains audible against French-accented counterparts" states June is
# American. Such a sentence is dropped before the conflicting-accent scan so a
# correct contrast clause never reads as a blend; a real blend ("speaks with a
# French and American accent") carries no contrast marker and still fails closed.
_CONTRAST_MARKER = re.compile(
    r"\b(?:against|unlike|distinct from|distinguished from|different from|rather than|in contrast to|"
    r"contrasted with|instead of|as opposed to|counterparts?|by comparison)\b",
    re.IGNORECASE,
)


def _contrast_free(text: str) -> str:
    return " ".join(s for s in re.split(r"(?<=[.!?])\s+", text) if not _CONTRAST_MARKER.search(s))


# Opposite-gender word forms that are unambiguous on their own (word-boundary
# matched): only these trigger a contradiction, avoiding the woman/man
# substring overlap ("woman" contains "man").
_OPPOSITE_FORMS = {
    "male": ("woman", "female", "feminine", "lady", "she"),
    "female": ("man", "male", "masculine", "gentleman", "he"),
}


# ##################################################################
# self-only voice direction
# A comparison with another actor is not a trait of this actor. Remove those
# clauses from the actual TTS instruction as well as validation, so a line
# such as 'distinct from French-accented characters' cannot recolor an American.
def self_description(description: str) -> str:
    parts = []
    marker = re.compile(r"\b(?:that\s+distinguish\w*|distinguish\w*|differentiat\w*|distinct(?:ive(?:ness)?|ly)?\s+from|different\s+from|contrasts?\s+with|in contrast|unlike|rather than|compared (?:with|to)|without|avoid(?:ing)?|not)\b", re.IGNORECASE)
    for sentence in re.split(r"(?<=[.!?])\s+", description.strip()):
        match = marker.search(sentence)
        if match:
            sentence = sentence[:match.start()].rstrip(" ,;:-")
        clauses = re.split(r"\s*,\s*but\s+|\s*;\s*", sentence, flags=re.IGNORECASE)
        kept = []
        for clause in clauses:
            if re.search(r"\b(?:when|while|during)\b", clause, re.IGNORECASE) and re.search(
                r"\b(?:sing\w*|perform\w*|music\w*)\b", clause, re.IGNORECASE
            ):
                # Preserve an independent spoken clause before a mode adjunct.
                if not re.search(r"\b(?:sing\w*|perform\w*|music\w*)\b", re.split(
                    r"\b(?:when|while|during)\b", clause, maxsplit=1, flags=re.IGNORECASE
                )[0], re.IGNORECASE):
                    prefix = re.split(r"\b(?:when|while|during)\b", clause, maxsplit=1, flags=re.IGNORECASE)[0]
                    if prefix.strip(" ,;:-"):
                        kept.append(prefix.strip(" ,;:-"))
                continue
            kept.append(clause)
        sentence = "; ".join(kept).strip(" ,;:-")
        if sentence:
            parts.append(sentence if sentence[-1] in ".!?" else sentence + ".")
    return " ".join(parts)


_MUSICAL_HARD = re.compile(
    r"\b(?:over-singing|sing-song|singsong|singer['’]s|singing|sings|sing|sung|"
    r"melodic|melodious|musical(?:ly|ity)?|lyrical|chant(?:ing|ed)?|croon\w*|tuneful|"
    r"warbl\w*|operatic|vibrato|harmon(?:y|ious)|true tone|musical tones?)\b", re.IGNORECASE
)
# "poetic cadence" / "rhythmic cadence" describe SPEECH rhythm, not sung delivery, so they are
# NOT banned; only genuine sung/melodic terms above flag a description as musical delivery.


def musical_delivery_terms(text: str) -> list[str]:
    terms = [match.group().lower() for match in _MUSICAL_HARD.finditer(text)]
    for clause in re.split(r"[.,;:!?]|\b(?:but|when|while)\b", text, flags=re.IGNORECASE):
        if not re.search(r"\b(?:accent|dialect|coastal|regional|upbringing)\b", clause, re.IGNORECASE):
            terms.extend(match.group().lower() for match in re.finditer(r"\b(?:lilt|lilting)\b", clause, re.IGNORECASE))
    return list(dict.fromkeys(terms))


# Deterministic clause filter: drop every clause for which `flagged` returns terms, keeping all
# other clauses (gender, age, accent, pitch, pace, warmth, etc.) verbatim.
def strip_clauses(description: str, flagged) -> str:
    kept: list[str] = []
    for sentence in re.split(r"(?<=[.!?])\s+", description.strip()):
        clauses = re.split(r"\s*,\s*|\s*;\s*|\s+and\s+|\s+with\s+", sentence, flags=re.IGNORECASE)
        if not any(flagged(clause) for clause in clauses):
            # an untouched sentence keeps its exact wording
            if sentence.strip():
                kept.append(sentence.strip())
            continue
        survivors = [c.strip(" ,;:-") for c in clauses if c.strip(" ,;:-") and not flagged(c)]
        rebuilt = ", ".join(survivors).strip(" ,;:-")
        if rebuilt:
            kept.append(rebuilt if rebuilt[-1] in ".!?" else rebuilt + ".")
    return " ".join(kept)


# Deterministic last-resort sanitizer: drop any clause that carries a sung-delivery term so a
# description always reduces to plain spoken qualities. Used after the one bounded model repair so
# the pipeline never fails closed just because the model re-emitted a sung word.
def strip_musical_delivery(description: str) -> str:
    return strip_clauses(description, musical_delivery_terms)


# A missing age cue is an omission, not a contradiction: the plan already knows the age.
# Deterministic last resort after the bounded repair: state the plan's own age so the
# reference clip is designed at the planned age. Anything that contradicts the plan is
# never "filled in" here; the caller re-checks and still fails closed.
_AGE_PHRASE = {
    "child": "child",
    "teen": "teenage",
    "young_adult": "young adult",
    "adult": "adult",
    "middle_aged": "middle-aged",
    "older": "older",
}


def add_planned_age_cue(description: str, profile: dict) -> str:
    band = _effective_age_band(profile)
    phrase = _AGE_PHRASE.get(band or "")
    if not phrase:
        return description
    approx = " ".join(str(profile.get("approx_age") or "").split())
    stated = f"Age: {approx}, a {phrase} voice." if approx else f"Age: a {phrase} voice."
    text = description.strip()
    return f"{text} {stated}" if text else stated


# Loud, projected or performed delivery. Measured on real Breeze voice designs, these words push
# a described deep male voice well above its speaking range (a "booming" rich male at 200-260 Hz);
# removing just their clauses brings designs back into range while keeping every other quality.
_LOUD_DELIVERY = re.compile(
    r"\b(?:loud\w*|boom\w*|theatric\w*|exaggerat\w*|project(?:s|ing|ion)?|bellow\w*|shout\w*|"
    r"dominat\w*|bombast\w*|bluster\w*)\b",
    re.IGNORECASE,
)


def loud_delivery_terms(text: str) -> list[str]:
    return list(dict.fromkeys(match.group().lower() for match in _LOUD_DELIVERY.finditer(text)))


# The voice-design instruction for a clip rejected for pitch: the same description without the
# loud-delivery clauses. It is only a design instruction; the stored description is unchanged.
def strip_loud_delivery(description: str) -> str:
    return strip_clauses(description, loud_delivery_terms)


# Low, hoarse or gravelly delivery. Symmetric to _LOUD_DELIVERY: when a female profile's verbatim
# Breeze design falls below its speaking pitch floor (e.g. "low-pitched", "hoarse", "rasping" on
# an older/female/light profile), removing those low-register clauses lets the fallback instruction
# reach the character's honest feminine pitch floor without changing the stored description.
_LOW_DELIVERY = re.compile(
    r"\b(?:low[- ]pitched|low\w*|deep\w*|depth|baritone|bass|hoarse\w*|gravel\w*|rasp\w*|husky|husk\w*|gruff\w*|growl\w*)\b",
    re.IGNORECASE,
)


def low_delivery_terms(text: str) -> list[str]:
    return list(dict.fromkeys(match.group().lower() for match in _LOW_DELIVERY.finditer(text)))


def strip_low_delivery(description: str) -> str:
    return strip_clauses(description, low_delivery_terms)


_DECADES = {"twenties": 20, "thirties": 30, "forties": 40, "fifties": 50, "sixties": 60, "seventies": 70, "eighties": 80, "nineties": 90}
# one stated age RANGE: "late 30s to 40s", "mid 30s-40s", "fifties or sixties"
_RANGE_END = r"(?:(?:early|mid(?:dle)?|late)\s+)?(?:\d{1,3}s?|" + "|".join(_DECADES) + r")"
_STATED_RANGE = re.compile(r"\b" + _RANGE_END + r"\s*(?:-|–|to|or|through)\s*" + _RANGE_END + r"\b")


def _age_number(token: str) -> int | None:
    from src.age_constraints import _number

    return _number(token)


_WORD_AGE = (
    r"\b((?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)(?:[- ](?:one|two|three|four|five|six|seven|eight|nine))?"
    r"|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen"
    r"|one|two|three|four|five|six|seven|eight|nine)[- ]years?[- ]old\b"
)


def _effective_age_band(profile: dict) -> str | None:
    """The plan's band, or the band its own concrete approx_age falls in when the two disagree.

    The plan's normaliser already follows the numeric age; this keeps a plan
    persisted before a spelled-out age ("nineteen") was understood coherent.
    """
    from src.age_constraints import AGE_BAND_RANGES, numeric_age

    band = profile.get("age_band")
    age = numeric_age(profile.get("approx_age"))
    if age is None or band not in AGE_BAND_RANGES:
        return band
    low, high = AGE_BAND_RANGES[band]
    if low <= age <= high:
        return band
    return next((name for name, (lo, hi) in AGE_BAND_RANGES.items() if lo <= age <= hi), band)


def description_violations(description: str, profile: dict) -> list[str]:
    problems: list[str] = []
    text = self_description(description).lower()
    terms = musical_delivery_terms(text)
    if terms:
        problems.append("description specifies musical/sung delivery: " + ", ".join(terms)
                        + "; a spoken reference clip must be plain conversational speech")
    gender = profile.get("gender")
    if gender in ("male", "female"):
        stated = any(_mentions(text, w) for w in _GENDER_POSITIVE[gender])
        if not stated:
            problems.append(f"description does not state gender '{gender}'")
        if any(_mentions(text, w) for w in _OPPOSITE_FORMS[gender]):
            problems.append(f"description implies the opposite gender; plan says '{gender}'")
    age_band = _effective_age_band(profile)
    if age_band and age_band != "unknown":
        cues = _AGE_CUES.get(age_band, ())
        ranges = AGE_BAND_RANGES
        # a stated RANGE ("late 30s to 40s", "fifties or sixties") is ONE interval, read with the
        # cast plan's own parser so a plan and its check share one truth. It belongs to the band
        # its CENTRE falls in (a range that is mostly another band IS that other band), and its
        # members are consumed, so the lower bound of a range never reads as a standalone
        # contradictory age. Weyrs: plan middle_aged / approx "late 30s to 40s" — the description
        # restated the plan's own age and the flat list saw only the 30.
        range_free = text
        range_ages: list[int] = []
        for stated_range in re.findall(_STATED_RANGE, text):
            interval = parse_age_text(stated_range)
            if interval is None:
                continue
            lo, hi = interval
            centre = (lo + hi) / 2
            band_lo, band_hi = ranges.get(age_band, (0, -1))
            # in band: a marker inside it; out of band: a point the band check will reject
            range_ages.append(int(centre) if band_lo <= centre <= band_hi else hi)
            range_free = range_free.replace(stated_range, " ")
        numeric_ages = [int(value) for value in re.findall(r"\b(\d{1,3})[- ]years?[- ]old\b", range_free)]
        # a spelled-out age is an age too: "a nineteen-year-old woman"
        numeric_ages += [
            value for value in (_age_number(word) for word in re.findall(_WORD_AGE, range_free)) if value is not None
        ]
        # decade words are ages too: "in her fifties or sixties" is checked against the band
        # (a middle-aged 50s-60s woman is not "elderly"; a middle-aged "seventies" still fails)
        numeric_ages += [_DECADES[word] for word in re.findall(r"\b(" + "|".join(_DECADES) + r")\b", range_free)]
        # "in her early 20s" is an age too, not just "22 years old" or "twenties"
        numeric_ages += [int(value) for value in re.findall(r"\b(?:age[d]?|about|around|early|mid|late)\s+(\d{1,3})s?\b", range_free)]
        numeric_ages += range_ages
        numeric_match = any(ranges[age_band][0] <= age <= ranges[age_band][1] for age in numeric_ages) if age_band in ranges else False
        # "a 22-year-old woman" states an age, not "an old woman": word cues never read inside one
        worded = re.sub(r"\byears?[- ]old\b", " years of age", text)
        if cues and not any(_mentions(worded, cue) for cue in cues) and not numeric_match:
            problems.append(f"description has no '{age_band}' age cue")
        if numeric_ages and not numeric_match:
            problems.append(f"description states an incompatible numeric age for '{age_band}'")
        hard_age_cues = {
            "child": ("young child", "child voice", "child's voice", "little boy", "little girl"),
            "older": ("elderly", "old man", "old woman", "older adult", "older male", "older female", "older man", "older woman", "older voice"),
        }
        for other, cues_other in hard_age_cues.items():
            # Job seniority and relative age ('older sister') do not mean elderly.
            if other != age_band and any(_mentions(worded, cue) for cue in cues_other):
                problems.append(f"description implies age '{other}', plan says '{age_band}'")
    accent = (profile.get("accent") or "").lower()
    if accent and accent != "unknown":
        for needle, hints in _ACCENT_HINTS.items():
            if needle in accent:
                if not any(_mentions(text, h) for h in hints):
                    problems.append(f"description does not carry the '{accent}' accent")
                for other, other_hints in _ACCENT_HINTS.items():
                    if other != needle and any(re.search(rf"\b{re.escape(h)}(?:[- ]accented|(?: English)? accent)\b", _contrast_free(text), re.IGNORECASE) for h in other_hints):
                        problems.append(f"description specifies a conflicting {other} accent")
                break
    # explicit textual speaking-voice evidence outranks everything inferred:
    # a description must carry the register the book states for this person
    problems += register_violations(description, profile.get("stated_voice") or [])
    if profile.get("vocal_size") == "rich":
        if not any(_mentions(text, word) for word in ("deep", "low", "baritone", "bass", "rich", "resonant", "full-bodied")):
            problems.append("description does not carry the rich/resonant vocal size")
        if re.search(r"(?<!not )(?<!no )(?<!avoiding )\b(?:squeaky|high-pitched)\b", text):
            problems.append("description specifies a thin/high voice contrary to rich vocal size")
    return problems


def _repair_prompt(char_id: str, bio: str, profile: dict, violations: list[str]) -> str:
    lines = [f"Character id: {char_id}", f"Biography:\n{bio}", "", "Your previous reply violated the casting plan:"]
    lines += [f"- {v}" for v in violations]
    lines.append(
        "\nRewrite the acoustic description so it satisfies EVERY plan constraint exactly "
        "(gender, age band, accent). Reply with the description text only."
    )
    return "\n".join(lines)


# ##################################################################
# generate acoustic for one
# one conversation turn with deterministic plan validation and a single
# bounded repair re-ask; still-contradicting output fails closed
async def _acoustic_for_one(char_id: str, bio: str, profile: dict | None) -> str:
    prompt = f"{SYSTEM_PROMPT}\n\nCharacter id: {char_id}\nBiography:\n{bio}"
    if profile:
        from src.cast_plan import profile_block

        prompt += f"\n\nCASTING PLAN PROFILE:\n{profile_block({'characters': {char_id: profile}}, char_id)}"
    acoustic = self_description((await ask_cached_async(prompt)).strip())
    violations = description_violations(acoustic, profile or {})
    if not violations:
        return acoustic
    repair = prompt + "\n\nPrevious reply:\n" + acoustic + "\n\n" + _repair_prompt(char_id, bio, profile, violations)
    repaired = self_description((await ask_cached_async(repair)).strip())
    remaining = description_violations(repaired, profile or {})
    if remaining:
        raise ValueError(f"acoustic description for {char_id} contradicts the plan: {'; '.join(remaining)}")
    return repaired


# ##################################################################
# generate acoustic descriptions
# Use the same verified plan and native LLM boundary as all other casting.
async def generate_acoustic_descriptions(output_dir: Path) -> dict[str, str]:
    from src.cast_plan import SIDECAR_VOICES, write_plan_sidecar
    from src.voice_assets import require_current_descriptions

    voices_path = output_dir / "voices.json"
    voices = json.loads(voices_path.read_text(encoding="utf-8"))
    plan = require_current_descriptions(output_dir)
    profiles = plan["characters"] if plan else {}
    out = {}
    for char_id, info in voices.items():
        acoustic = await _acoustic_for_one(char_id, info.get("description") or info.get("bio") or "", profiles.get(char_id))
        out[char_id] = acoustic
        info["acoustic"] = acoustic
    voices_path.write_text(json.dumps(voices, indent=2, ensure_ascii=False), encoding="utf-8")
    if plan:
        write_plan_sidecar(output_dir, plan["fingerprint"], SIDECAR_VOICES)
    return out


# ##################################################################
# generate one
# Reject stale/missing identity before making any model request.
async def generate_one(output_dir: Path, char_id: str) -> str:
    from src.voice_assets import require_current_descriptions

    voices = json.loads((output_dir / "voices.json").read_text(encoding="utf-8"))
    if char_id not in voices:
        raise ValueError(f"{char_id} not in voices.json")
    plan = require_current_descriptions(output_dir)
    profile = plan["characters"].get(char_id) if plan else None
    return await _acoustic_for_one(char_id, voices[char_id].get("description") or voices[char_id].get("bio") or "", profile)
