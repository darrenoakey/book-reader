"""Explicit speaking-voice evidence: what the book TEXT says about how a person sounds.

The character-analysis model proposes typed items ("her voice was a gravelly
bass") with the exact source quote. Nothing it proposes is trusted: every item
passes a deterministic gate before it can reach a cast plan.

1. The quote must literally occur in the chapter text (only typographic quote
   marks, apostrophes and whitespace are folded).
2. The quote must be a statement about a voice or way of speaking.
3. The character must be the attributed participant of the quote's own
   sentence. That means the sentence names them and nobody else; or the quote
   names them and nobody else; or the sentence names no one and the nearest
   earlier sentence in the same paragraph that names anyone names only them
   (pronoun continuation). A clue that names someone else is never moved onto
   a neighbour.

Names come from the chapter's analysed cast plus the series' established
identities: a name word shared by two people identifies neither. Nothing here
knows any particular book or character.

The register vocabulary (low versus high) is a generic acoustic vocabulary. It
lets a stated range be compared with a voice description by attribute rather
than by model judgement.
"""

from __future__ import annotations

import re
import unicodedata

KIND = "speaking_voice"
ASPECTS = ("pitch", "quality", "accent", "manner")
MIN_QUOTE = 8
MAX_QUOTE = 400

# The prompt fragment shared by the full character-analysis pass and the
# voice-only backfill pass (one wording, one gate).
PROMPT_SECTION = """VOICE EVIDENCE — separately, list every EXPLICIT statement in the text about how a character's SPEAKING voice sounds: pitch or vocal range (e.g. bass, baritone, tenor, alto, soprano, deep, high), vocal quality (gravelly, husky, breathy, nasal, rich, thin), accent or dialect, or manner of speech (drawl, lisp, stammer, clipped). Only statements the text actually makes — never infer one from age, gender, size or name. Copy the quote EXACTLY, character for character, from the text (one sentence or less). Attribute each to the character the sentence is about; a sentence about one character that happens to sit next to another is the first character's evidence, never the neighbour's. If the text makes no such statement, the list is empty."""
PROMPT_SHAPE = '[{"character_id": "id", "aspect": "pitch|quality|accent|manner", "quote": "exact words from the text", "fact": "short plain restatement"}]'

_VOICE_TERMS = re.compile(
    r"\b(?:voice\w*|tone\w*|accent\w*|drawl\w*|lisp\w*|stammer\w*|stutter\w*|brogue|burr|twang|"
    r"baritone|bass|basso|tenor|soprano|alto|contralto|treble|falsetto|spoke|speak\w*|said|says|"
    r"growl\w*|whisper\w*|rasp\w*|croak\w*|rumbl\w*|squeak\w*|shrill\w*|boom\w*|sounding)\b",
    re.IGNORECASE,
)

# generic title/honorific/kinship words never identify one person
_NON_NAME_WORDS = frozenset(
    ["the", "of", "and", "a", "an", "de", "da", "di", "von", "van", "der", "la", "le", "el", "mr", "mrs", "ms", "miss", "mister", "master", "mistress", "lord", "lady", "sir", "dame", "dr", "doctor", "professor", "captain", "commander", "king", "queen", "prince", "princess", "uncle", "aunt", "old", "young", "little", "big", "father", "mother", "brother", "sister", "son", "daughter", "grandfather", "grandmother"]
)

LOW = "low"
HIGH = "high"
# word-boundary terms; tenor/alto/mezzo are mid registers and constrain nothing
_REGISTER_TERMS = {
    LOW: ("bass", "basso", "baritone", "contralto", "deep", "deeper", "deep-voiced", "low-pitched",
          "low pitched", "low voice", "low register", "low-register", "booming", "rumbling", "sonorous"),
    HIGH: ("soprano", "treble", "falsetto", "high-pitched", "high pitched", "high voice", "high-voiced",
           "high register", "high-register", "shrill", "squeaky", "squeaking", "piping voice"),
}
_NEGATION = re.compile(r"\b(?:not|never|no|without|nor|rather than|instead of)\s+(?:\w+\s+){0,2}$", re.IGNORECASE)


# ##################################################################
# fold
# literal comparison that ignores only typography: NFKC, curly quotes and
# apostrophes folded to straight ones, whitespace runs collapsed
def fold(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.translate({0x2018: "'", 0x2019: "'", 0x201B: "'", 0x2032: "'", 0x201C: '"', 0x201D: '"', 0x201F: '"', 0x2033: '"'})
    return re.sub(r"\s+", " ", text).strip()


# ##################################################################
# name tokens
# the words that identify one person: words of each of their names/aliases
# and id minus titles and kinship words; a name made only of such words
# identifies by its full phrase
def name_tokens(char_id: str, names: str | list[str]) -> set[str]:
    names = [names] if isinstance(names, str) else list(names)
    words = set()
    for source in [*names, char_id.replace("_", " ")]:
        for word in re.findall(r"[^\W\d_]+(?:'[^\W\d_]+)?", fold(source).casefold()):
            if len(word) >= 3 and word not in _NON_NAME_WORDS:
                words.add(word)
    if not words:
        words |= {fold(n).casefold() for n in names if fold(n).strip()}
    return words


def _distinct_tokens(people: dict[str, str | list[str]]) -> dict[str, set[str]]:
    tokens = {char_id: name_tokens(char_id, names) for char_id, names in people.items()}
    owners: dict[str, set[str]] = {}
    for char_id, words in tokens.items():
        for word in words:
            owners.setdefault(word, set()).add(char_id)
    return {char_id: {w for w in words if len(owners[w]) == 1} for char_id, words in tokens.items()}


# a word that names one person but stands directly before ANOTHER person's name
# is a title in that position ("Harper Elgion", "Captain Reed"), not a mention
_WORD = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)?")


def _named(text: str, tokens: dict[str, set[str]]) -> set[str]:
    folded = fold(text).casefold()
    owner_of: dict[str, str] = {word: char_id for char_id, words in tokens.items() for word in words}
    words = [(m.group(0).removesuffix("'s"), m.start(), m.end()) for m in _WORD.finditer(folded)]
    named: set[str] = set()
    for index, (word, _, end) in enumerate(words):
        owner = owner_of.get(word)
        if owner is None:
            continue
        if index + 1 < len(words):
            following, start, _ = words[index + 1]
            next_owner = owner_of.get(following)
            if next_owner and next_owner != owner and not folded[end:start].strip():
                continue
        named.add(owner)
    # multi-word name phrases (names made only of title words) match as phrases
    for char_id, char_words in tokens.items():
        if any(" " in w and re.search(rf"(?<![\w']){re.escape(w)}(?![\w])", folded) for w in char_words):
            named.add(char_id)
    return named


# ##################################################################
# unknown names
# capitalised words inside a sentence (not its first word, not right after an
# opening quote) that are no known person's name word: a person the cast does
# not know is still a person, so their presence blocks attribution to anyone
_CAPITAL = re.compile(r"(?<![\w'\"])([A-Z][\w']+)")


def _unknown_names(sentence: str, tokens: dict[str, set[str]]) -> set[str]:
    known = set().union(*tokens.values()) if tokens else set()
    found = set()
    for match in _CAPITAL.finditer(sentence):
        before = sentence[: match.start()].rstrip()
        if not before or before[-1] in "\"'([:;.!?-—":
            continue
        word = match.group(1).casefold()
        word = word.removesuffix("'s")
        if word in _NON_NAME_WORDS or word in {"i", "i'm", "i'd", "i'll", "i've"} or word in known:
            continue
        found.add(word)
    return found


_SENTENCE_END = re.compile(r"""(?<=[.!?])["')\]]*\s+""")


def _sentences(paragraph: str) -> list[tuple[int, int]]:
    spans = []
    start = 0
    for match in _SENTENCE_END.finditer(paragraph):
        spans.append((start, match.end()))
        start = match.end()
    if start < len(paragraph):
        spans.append((start, len(paragraph)))
    return spans


# ##################################################################
# attribution
# returns None when the quote is attributable to char_id, else the drop reason.
# people: {char_id: name or [names/aliases]} for everyone the book knows.
def attribution_problem(text: str, quote: str, char_id: str, people: dict) -> str | None:
    needle = fold(quote)
    if len(needle) < MIN_QUOTE or len(needle) > MAX_QUOTE:
        return "quote_length"
    # literal presence first: an invented quote is reported as invented
    if needle not in fold(text):
        return "quote_not_in_text"
    if not _VOICE_TERMS.search(needle):
        return "not_a_voice_statement"
    tokens = _distinct_tokens(people)
    if not tokens.get(char_id):
        return "character_has_no_identifying_name"
    for raw_paragraph in text.split("\n"):
        paragraph = fold(raw_paragraph)
        position = paragraph.find(needle)
        if position < 0:
            continue
        end = position + len(needle)
        spans = _sentences(paragraph)
        overlapping = [i for i, (s, e) in enumerate(spans) if s < end and e > position]
        in_quote = _named(needle, tokens)
        # Subject context for a pronoun-only quote stops at the quote: a name in a
        # trailing clause AFTER the quote (e.g. a place like "Benden wine") cannot be
        # the antecedent of a pronoun subject stated earlier, so it must not poison
        # attribution. Names at or before the quote still compete as the subject.
        subject_context = paragraph[spans[overlapping[0]][0] : end]
        in_scope = _named(subject_context, tokens)
        strangers = _unknown_names(subject_context, tokens)
        if in_scope == {char_id} and not strangers:
            return None
        if in_scope or strangers:
            if in_quote == {char_id} and not _unknown_names(needle, tokens):
                return None
            if char_id not in in_scope or (in_quote and char_id not in in_quote):
                return "names_another_character"
            return "unresolved_name_in_context" if strangers else "ambiguous_attribution"
        for index in range(overlapping[0] - 1, -1, -1):
            sentence = paragraph[spans[index][0] : spans[index][1]]
            earlier = _named(sentence, tokens)
            if earlier or _unknown_names(sentence, tokens):
                return None if earlier == {char_id} and not _unknown_names(sentence, tokens) else "pronoun_resolves_elsewhere"
        return "no_attributed_participant"
    return "quote_not_in_text"


# ##################################################################
# verify
# gate the model's proposed items against the chapter text; returns
# (kept {char_id: [items]}, dropped [{item, reason}])
def verify_items(
    text: str,
    raw_items: object,
    chapter: str,
    cast: dict,
    established: dict | None = None,
) -> tuple[dict[str, list[dict]], list[dict]]:
    people = {**(established or {}), **cast}
    kept: dict[str, list[dict]] = {}
    dropped: list[dict] = []
    for raw in raw_items if isinstance(raw_items, list) else []:
        if not isinstance(raw, dict):
            dropped.append({"item": raw, "reason": "malformed"})
            continue
        char_id = raw.get("character_id") or raw.get("id")
        quote = raw.get("quote")
        aspect = str(raw.get("aspect") or "").strip().lower()
        if not isinstance(char_id, str) or char_id not in cast:
            dropped.append({"item": raw, "reason": "unknown_character"})
            continue
        if not isinstance(quote, str) or aspect not in ASPECTS:
            dropped.append({"item": raw, "reason": "malformed"})
            continue
        reason = attribution_problem(text, quote, char_id, people)
        if reason:
            dropped.append({"item": raw, "reason": reason})
            continue
        item = {
            "kind": KIND,
            "aspect": aspect,
            "chapter": chapter,
            "quote": fold(quote),
            "fact": str(raw.get("fact") or "").strip()[:200],
        }
        bucket = kept.setdefault(char_id, [])
        if item not in bucket:
            bucket.append(item)
    return kept, dropped


# ##################################################################
# merge
# order-preserving union of evidence lists (identity = provenance + quote)
def merge(*lists: object) -> list[dict]:
    out: list[dict] = []
    seen: set[tuple] = set()
    for items in lists:
        for item in items if isinstance(items, list) else []:
            if not isinstance(item, dict):
                continue
            key = (item.get("book"), item.get("chapter"), item.get("quote"), item.get("kind"), item.get("aspect"))
            if key not in seen:
                seen.add(key)
                out.append(item)
    return out


# ##################################################################
# registers
# which pitch registers a text asserts (negated mentions do not count)
def registers(text: str) -> set[str]:
    lowered = fold(text).casefold()
    found = set()
    for register, terms in _REGISTER_TERMS.items():
        for term in terms:
            for match in re.finditer(rf"(?<![\w-]){re.escape(term)}(?![\w-])", lowered):
                if not _NEGATION.search(lowered[: match.start()]):
                    found.add(register)
    return found


# ##################################################################
# stated register
# the single register the stated evidence agrees on, with its first quote;
# contradictory or register-free evidence constrains nothing
def stated_register(items: list[dict]) -> tuple[str, str] | None:
    seen: dict[str, str] = {}
    for item in items or []:
        if not isinstance(item, dict) or item.get("aspect") not in ("pitch", "quality"):
            continue
        for register in registers(str(item.get("quote") or "")):
            seen.setdefault(register, str(item.get("quote")))
    if len(seen) != 1:
        return None
    return next(iter(seen.items()))


# ##################################################################
# register violations
# a description must carry the stated register and must not assert the other
def register_violations(description: str, stated: list[dict]) -> list[str]:
    target = stated_register(stated)
    if target is None:
        return []
    register, quote = target
    found = registers(description)
    problems = []
    opposite = HIGH if register == LOW else LOW
    if opposite in found:
        problems.append(f"description gives a {opposite} voice but the book text states a {register} one: \u201c{quote}\u201d")
    if register not in found:
        problems.append(f"description does not carry the {register} register the book text states: \u201c{quote}\u201d")
    return problems


__all__ = [
    "ASPECTS",
    "KIND",
    "PROMPT_SECTION",
    "PROMPT_SHAPE",
    "attribution_problem",
    "fold",
    "merge",
    "name_tokens",
    "register_violations",
    "registers",
    "stated_register",
    "verify_items",
]
