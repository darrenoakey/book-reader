"""Production pronunciation lexicon: consistent spoken name renderings.

The lexicon is a per-production, human-editable ``pronunciation.json``:
``{name: respelling}``. It is drafted ONCE from the cast through the central
LLM (``src.llm``), inherited through ``series.json`` parents (child entries
override), and thereafter never regenerated — an approved entry is a pinned
decision. New drafts only include names that are not already inherited. Respellings are applied ONLY to the text handed to the TTS engine at
the audio choke point (``src.audio_synth.plan_chapter``); canonical script
JSONL and timeline display text always keep the author's spelling.

Matching uses NFKC, canonical caseless folding, whitespace collapse, and apostrophe folding
(so ``T'gellan`` and ``T\u2019gellan`` share one entry). The longest exact key
wins: word edges cannot split words, while literal punctuation in a key
supplies its own boundary. Possessive suffixes stay untouched unless the key includes the suffix. Replacements are never re-matched. Colliding normalized
keys fail closed rather than picking an arbitrary winner.

The content digest (``lexicon_digest``) is computed from the actual edited
file bytes throughout the series chain plus the matching/rendering algorithm version, so any human edit
changes every derived cache identity BEFORE any cache shortcut. A production
with no lexicon has the empty digest; the final speech policy still
normalizes uppercase runs and repairs validated cast fragments. Changed
speech is bound separately without invalidating untouched legacy audio.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from src.casting_llm import ask_cached
from src.data_recovery import OperationalError
from src.series_voices import series_parent

LEXICON_FILE = "pronunciation.json"
LEXICON_FORMAT = "pronunciation-lexicon-v1"

# ##################################################################
# algorithm versions
# These strings are part of the digest: changing the matching or rendering
# semantics must invalidate cached audio even when the entries are unchanged.
MATCH_VERSION = "pronounce-match-v4"
PREVIOUS_MATCH_VERSION = "pronounce-match-v3"
RENDER_VERSION = "pronounce-render-v5"
# Chapter fingerprints can compare current spoken replacements against the
# exact previous algorithm prefix, only if final whole speech is unchanged.
PREVIOUS_RENDER_VERSION = "pronounce-render-v4"

# ##################################################################
# name normalization
# Apostrophe variants share one identity; NFKC handles typographic drift.
_APOSTROPHES = str.maketrans(dict.fromkeys("\u2019\u02bc`", "'"))
_MAX_PARENT_DEPTH = 32
# Ordinary punctuation and line breaks are not evidence of a damaged name.
_FRAGMENT_GAP = r"[ \u00ad\u2010\u2011-]+"
_FRAGMENT_SPLIT = re.compile(_FRAGMENT_GAP)
# Ordinary grammatical words cannot supply convincing evidence of a split
# invented name. Explicit matching aliases still win before fragment repair.
_PROSE_WORDS = frozenset(["a", "i", "am", "an", "as", "at", "be", "by", "do", "go", "he", "if", "in", "is", "it", "me", "my", "no", "of", "on", "or", "so", "to", "up", "us", "we", "all", "and", "any", "are", "but", "can", "did", "for", "had", "has", "her", "him", "his", "how", "its", "may", "not", "now", "one", "our", "out", "own", "per", "saw", "say", "see", "she", "some", "than", "that", "the", "them", "then", "they", "this", "those", "too", "two", "was", "were", "what", "when", "who", "why", "will", "with", "you", "your", "into", "over", "just", "like", "only", "from", "more", "most", "much", "less", "very", "away", "here", "there", "thing", "things", "side"])
_UPPER_SPEECH_TOKEN = re.compile(r"(?<![A-Za-z])[A-Z]+(?![A-Za-z])")
_SPELLED_PARTS = re.compile(r"(?<![\w'’])[A-Za-z](?:[ .\u2010\u2011-]+[A-Za-z](?![\w'’]))+")



def _fold_normalized(text: str) -> str:
    # Canonical caseless matching decomposes both before and after casefold.
    # In particular, a fold can introduce or turn combining marks into starters.
    return unicodedata.normalize("NFD", unicodedata.normalize("NFD", text.translate(_APOSTROPHES)).casefold())


def fold_name(name: str) -> str:
    """The lookup identity: NFKC, apostrophe folding, casefold and collapsed whitespace."""
    return " ".join(_fold_normalized(unicodedata.normalize("NFKC", name)).split())


def _unique_names(names: Iterable[str], where: Path | str) -> None:
    seen: dict[str, str] = {}
    for name in names:
        key = fold_name(name)
        if key in seen:
            raise OperationalError(
                "pronunciation_lexicon_collision",
                f"{where}: {name!r} and {seen[key]!r} normalize to the same name; merge them",
            )
        seen[key] = name


# ##################################################################
# write lexicon atomically
# a crash mid-write can never leave a torn lexicon behind
def _write_atomic(path: Path, document: dict) -> None:
    partial = path.with_suffix(f"{path.suffix}.partial")
    partial.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    partial.replace(path)


def _unique_json_object(pairs: list[tuple[str, object]], path: Path, error_code: str) -> dict[str, object]:
    document: dict[str, object] = {}
    for key, value in pairs:
        if key in document:
            raise OperationalError(error_code, f"{path}: duplicate JSON key {key!r}")
        document[key] = value
    return document


@dataclass(frozen=True)
class _Lexicon:
    entries: dict[str, str]
    verified_same_spoken: dict
    raw: bytes


def _read_lexicon(path: Path) -> _Lexicon | None:
    try:
        raw = path.read_bytes()
        document = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=lambda pairs: _unique_json_object(pairs, path, "pronunciation_lexicon_collision"),
        )
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as error:
        raise OperationalError(
            "pronunciation_lexicon_unreadable", f"pronunciation lexicon is unreadable: {path}"
        ) from error
    if not isinstance(document, dict) or document.get("format") != LEXICON_FORMAT:
        raise OperationalError(
            "pronunciation_lexicon_format", f"{path} is not a {LEXICON_FORMAT} lexicon"
        )
    entries = document.get("entries")
    if not isinstance(entries, dict) or not all(
        isinstance(name, str) and isinstance(respelling, str) for name, respelling in entries.items()
    ):
        raise OperationalError(
            "pronunciation_lexicon_entries", f"{path} entries must be a string-to-string object"
        )
    variants = document.get("verified_same_spoken", {})
    if not isinstance(variants, dict):
        raise _variant_error(path, "verified_same_spoken must be an object")
    _unique_names(variants, path)
    return _Lexicon(_validated_entries(entries, path), variants, raw)


# ##################################################################
# validated entries
# Structural + collision validation of one entry map. Colliding normalized
# keys (T'gellan vs T\u2019gellan) fail closed: the human resolves them.
def _validated_entries(entries: dict[str, str], where: Path) -> dict[str, str]:
    for name, respelling in entries.items():
        if not fold_name(name) or not respelling.strip():
            raise OperationalError(
                "pronunciation_lexicon_entry_empty", f"{where}: empty name or respelling for {name!r}"
            )
    _unique_names(entries, where)
    return dict(entries)


def load_entries(project: Path) -> dict[str, str]:
    """This production's own lexicon entries (no inheritance); {} when absent."""
    source = _read_lexicon(Path(project) / LEXICON_FILE)
    return source.entries if source else {}


# ##################################################################
# parent chain
# series.json parent chain, nearest-first, cycle- and depth-bounded; a
# recorded-but-missing parent already fails closed inside series_parent.
def _parent_chain(project: Path) -> list[Path]:
    chain: list[Path] = []
    seen = {Path(project).resolve()}
    current = Path(project)
    while True:
        parent = series_parent(current)
        if parent is None:
            return chain
        parent = parent.resolve()
        if parent in seen or len(chain) >= _MAX_PARENT_DEPTH:
            raise OperationalError(
                "pronunciation_series_cycle", f"series parent chain loops or exceeds {_MAX_PARENT_DEPTH}: {parent}"
            )
        seen.add(parent)
        chain.append(parent)
        current = parent


# ##################################################################
# effective lexicon and cache identity from the same validated file bytes
@dataclass(frozen=True)
class Pronunciation:
    digest: str
    entries: dict[str, str]
    pattern: re.Pattern | None
    fragmented_pattern: re.Pattern | None = None
    fragment_entries: dict[str, str] | None = None

    def replacements(self, text: str) -> Iterator[tuple[int, int, str]]:
        """Yield nonoverlapping replacements as original-text offsets and respellings."""
        exact = _replacements(text, self.entries, self.pattern)
        if self.fragmented_pattern is None:
            return exact
        return _merge_matches(exact, _fragment_matches(
            text, self.fragment_entries if self.fragment_entries is not None else self.entries, self.fragmented_pattern,
        ))

    def substituted(self, text: str) -> str:
        """Lexicon-only intermediate; preserve nonmatching source verbatim."""
        out: list[str] = []
        cursor = 0
        for start, end, respelling in self.replacements(text):
            out.extend((text[cursor:start], respelling))
            cursor = end
        out.append(text[cursor:])
        return "".join(out)

    def render(self, text: str) -> str:
        # Final plain-TTS input, including non-lexicon prose. Never apply
        # this policy to canonical display text, script JSONL or timeline.
        return normalize_uppercase_runs(self.substituted(text))


def normalize_uppercase_runs(text: str) -> str:
    """Lower consecutive Unicode uppercase letters; leave single capitals."""
    out: list[str] = []
    start = index = 0
    while index < len(text):
        if not (text[index].isalpha() and text[index].isupper()):
            index += 1
            continue
        end, count = index + 1, 1
        while end < len(text):
            char = text[end]
            if char.isalpha() and char.isupper():
                count += 1
            elif not unicodedata.category(char).startswith("M"):
                break
            end += 1
        if count >= 2:
            out.extend((text[start:index], text[index:end].lower()))
            start = end
        index = end
    out.append(text[start:])
    return "".join(out)


def resolve_pronunciation(project: Path) -> Pronunciation:
    project = Path(project)
    directories = [project, *_parent_chain(project)]
    sources = [_read_lexicon(directory / LEXICON_FILE) for directory in directories]
    cast = [_cast_owners(directory, required=False) for directory in directories]
    # Only validated cast display names, never routing IDs or aliases. The
    # nearest cast is authoritative; explicit inherited lexicon entries
    # override this fragmented-only plain-spelling fallback.
    fallback: dict[str, str] = {}
    for owners in reversed(cast):
        for name in owners.values():
            key = fold_name(name)
            if re.fullmatch(r"[a-z]{3,32}", key):
                fallback[key] = name.lower()
    if not any(sources):
        return Pronunciation("", {}, None, _fragment_pattern(fallback), fallback)
    merged: dict[str, str] = {}
    for source in reversed(sources):
        if source is not None:
            merged.update((fold_name(name), _speakable(name, respelling)) for name, respelling in source.entries.items())
    for spelling, respelling in _verified_variants(directories, sources, cast).items():
        merged.setdefault(spelling, respelling)
    digest = hashlib.sha256(f"{MATCH_VERSION}\0{RENDER_VERSION}\0".encode())
    if not any(sources[1:]):
        # Keep the standalone digest layout (version prefix plus raw bytes).
        digest.update(sources[0].raw)
    else:
        digest.update(b"series-lexicon-v1\0")
        for source in sources:
            raw = source.raw if source is not None else b""
            digest.update(len(raw).to_bytes(8, "big"))
            digest.update(raw)
    fallback = {key: value for key, value in fallback.items() if key not in merged}
    if fallback:
        digest.update(b"fragment-cast-v1\0")
        digest.update(json.dumps(sorted(fallback.items()), ensure_ascii=False).encode())
    fragments = {**fallback, **merged}
    return Pronunciation(digest.hexdigest(), merged, _pattern_for(merged), _fragment_pattern(fragments), fragments)


def lexicon_digest(project: Path) -> str:
    return resolve_pronunciation(project).digest


def effective_lexicon(project: Path) -> dict[str, str]:
    return resolve_pronunciation(project).entries


# Find exact folded keys, longest first; boundary checks also need source offsets.
def _pattern_for(keys: Iterable[str]) -> re.Pattern | None:
    ordered = sorted(set(keys) - {""}, key=lambda key: (-len(key), key))
    if not ordered:
        return None
    alternation = "|".join(re.escape(key) for key in ordered)
    return re.compile(alternation)


def compile_matcher(names: list[str]) -> re.Pattern | None:
    """Compile the candidate pattern; rendering verifies word and source boundaries."""
    return _pattern_for(fold_name(name) for name in names)


def pronounce_text(text: str, project: Path) -> str:
    return resolve_pronunciation(project).render(text)


def _replacements(
    text: str, entries: dict[str, str], pattern: re.Pattern | None,
) -> Iterator[tuple[int, int, str]]:
    if pattern is None:
        return
    folded, boundaries = _fold_for_matching(text)
    word = _word_membership(folded)
    pos = 0
    while match := pattern.search(folded, pos):
        start, end = match.span()
        pos = start + 1
        if start not in boundaries or (start and word[start - 1] and word[start]):
            continue
        # Try shorter exact keys if the longest hit ends inside an original
        # character (e.g. '…' -> '...') or has no right-hand word boundary.
        while end > start:
            if (
                end in boundaries
                and (end == len(folded) or not (word[end - 1] and word[end]))
                and folded[start:end] in entries
            ):
                break
            end -= 1
        else:
            continue
        yield boundaries[start], boundaries[end], entries[folded[start:end]]
        pos = end

def _speakable(name: str, respelling: str) -> str:
    """Convert authored respellings to speakable plain text, never initials."""
    # Two or more isolated letters are an explicit spelling sequence. Also
    # catch a lone consonant separated from a larger phonetic syllable, but
    # keep ordinary vowels in respellings such as "a-DEE-va".
    parts = _FRAGMENT_SPLIT.split(respelling.strip())
    if _SPELLED_PARTS.search(respelling) or (
        len(parts) > 1 and any(len(part) == 1 and part.lower() in "bcdfghjklmnpqrstvxz" for part in parts)
    ):
        return name
    # Plain-text TTS may interpret all-cap stress markers as an initialism:
    # JAX-om becomes J-A-X-om. Lower only whole uppercase letter tokens in
    # approved lexicon respellings, never canonical source/prose, mixed-case
    # words or an explicit spelling fallback. Preserve the actual letters
    # and syllable boundaries; plain text has no reliable stress markup.
    spoken = _UPPER_SPEECH_TOKEN.sub(lambda match: match.group().lower(), respelling)
    # If the only pronunciation change was a syllable break in the exact
    # author's name, remove that artificial break too (JAX-om -> jaxom).
    # A genuinely different phonetic spelling keeps its vowel/syllable cues.
    if re.fullmatch(r"[A-Za-z]+(?:[-‐‑][A-Za-z]+)+", spoken):
        joined = re.sub(r"[-‐‑]", "", spoken)
        if fold_name(joined) == fold_name(name):
            return joined.lower()
    return spoken


def _fragment_pattern(entries: dict[str, str]) -> re.Pattern | None:
    # Only names already established in the effective lexicon can be repaired.
    names = sorted((key for key in entries if re.fullmatch(r"[a-z]{3,32}", key)), key=lambda key: (-len(key), key))
    if not names:
        return None
    gap = f"(?:{_FRAGMENT_GAP})?"
    # Skip ordinary intact words; a gap must begin within this name. Matching
    # ignores case (OCR drop caps lose it); _fragment_matches rejects prose.
    variants = "|".join(gap.join(name) for name in names)
    return re.compile(rf"(?<![\w’']) (?=[A-Za-z]+{_FRAGMENT_GAP}) (?:{variants}) (?![\w])", re.IGNORECASE | re.VERBOSE)


def _fragment_matches(
    text: str, entries: dict[str, str], pattern: re.Pattern,
) -> Iterator[tuple[int, int, str]]:
    for match in pattern.finditer(text):
        raw = match.group()
        parts = _FRAGMENT_SPLIT.split(raw)
        if len(parts) < 2:
            continue
        # "A lone" and "I van..." can be ordinary prose, not a split name.
        # Likewise never silently join multiple whole words on whitespace.
        separators = _FRAGMENT_SPLIT.findall(raw)
        spaces_only = all(sep.isspace() for sep in separators)
        has_singleton = any(len(part) == 1 for part in parts)
        if spaces_only and parts[0] in {"A", "a", "I", "i"}:
            continue
        # Known unusual names can be split at ANY internal position, not
        # just one-letter OCR drop caps (Jax om / Ja xom). Refuse a join
        # if a component is grammatical prose, an independently known
        # name, or a separately title-cased word. Exact source boundaries
        # and the one exact effective lexicon spelling are still required.
        if spaces_only and not has_singleton and (
            any(part.casefold() in _PROSE_WORDS or fold_name(part) in entries for part in parts)
            or any(part[0].isupper() and not part.isupper() for part in parts[1:])
        ):
            continue
        # A spaced one-letter English word beside a real word is prose, wherever
        # it sits: Dragonsdawn's "much less a trace" is not the name Lessa. A
        # name spaced out letter by letter (every part a single letter) stays.
        if (
            all(sep.isspace() for sep in separators)
            and any(part in {"a", "A", "I"} for part in parts)
            and any(len(part) > 1 for part in parts)
        ):
            continue
        # A typographic dash is ambiguous without a singleton (unless it is a
        # discretionary soft hyphen). Genuine known hyphenated names stay exact.
        if not spaces_only and not has_singleton and "\u00ad" not in raw:
            continue
        # Do not repair just part of a longer spelling chain, e.g. P-O-L-X.
        start, end = match.span()
        if re.search(r"[A-Za-z][\u2010\u2011-]$", text[max(0, start - 2):start]) or re.match(
            r"[\u2010\u2011-][A-Za-z]", text[end:end + 2],
        ):
            continue
        key = "".join(parts).casefold()
        if key in entries:
            yield start, end, entries[key]


def _merge_matches(
    exact: Iterator[tuple[int, int, str]], fragmented: Iterator[tuple[int, int, str]],
) -> Iterator[tuple[int, int, str]]:
    # Both streams use source offsets. An overlapping explicit lexicon match
    # wins, including a genuine hyphenated name or approved alias.
    fragment = next(fragmented, None)
    end = 0
    for match in exact:
        while fragment is not None and fragment[1] <= match[0]:
            if fragment[0] >= end:
                yield fragment
                end = fragment[1]
            fragment = next(fragmented, None)
        yield match
        end = match[1]
    while fragment is not None:
        if fragment[0] >= end:
            yield fragment
            end = fragment[1]
        fragment = next(fragmented, None)


def _is_mark(char: str) -> bool:
    return unicodedata.category(char).startswith("M")


def _word_membership(text: str) -> list[bool]:
    # Marks inherit their base's word status: i + dot is a word, but the
    # space + macron produced by NFKC of a standalone macron isn't.
    membership: list[bool] = []
    word = False
    for char in text:
        if not _is_mark(char):
            word = char.isalnum() or char == "_"
        membership.append(word)
    return membership


def _normalized_units(text: str) -> Iterator[tuple[int, str]]:
    """Yield original end offsets and units that can be NFKC-normalized independently."""
    start = 0
    normalize = unicodedata.normalize
    for end in range(1, len(text)):
        right = normalize("NFKC", text[end])
        # Marks can reorder or compose with the preceding starter. Some
        # starters also compose across the split, notably Hangul jamo.
        if not right or _is_mark(right[0]):
            continue
        left = normalize("NFKC", text[start:end])
        if normalize("NFKC", left + right) == left + right:
            yield end, left
            start = end
    if text:
        yield len(text), normalize("NFKC", text[start:])


def _fold_for_matching(text: str) -> tuple[str, dict[int, int]]:
    """Map only complete folded units back to source boundaries, never their interiors."""
    folded: list[str] = []
    boundaries = {0: 0}
    for end, unit in _normalized_units(text):
        for char in _fold_normalized(unit):
            if char.isspace():
                if folded and folded[-1] == " ":
                    # This collapsed space straddles the preceding boundary.
                    boundaries.pop(len(folded), None)
                    continue
                char = " "
            folded.append(char)
        boundaries[len(folded)] = end
    return "".join(folded), boundaries


# ##################################################################
# cast names
# Only display names are eligible. Routing aliases never authorize a respelling.
def _cast_owners(project: Path, *, required: bool = True) -> dict[str, str]:
    path = Path(project) / "characters.json"
    try:
        characters = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=lambda pairs: _unique_json_object(pairs, path, "pronunciation_cast_collision"),
        )
    except FileNotFoundError as error:
        if not required:
            return {}
        raise OperationalError("pronunciation_cast_missing", f"no characters.json in {project}") from error
    except (OSError, ValueError) as error:
        raise OperationalError("pronunciation_cast_unreadable", f"characters.json unreadable in {project}") from error
    if not isinstance(characters, dict):
        raise OperationalError("pronunciation_cast_unreadable", f"characters.json must be an object in {project}")
    names: dict[str, str] = {}
    owners: dict[str, str] = {}
    for char_id, info in characters.items():
        if char_id == "narrator" or not isinstance(info, dict) or not isinstance(info.get("name"), str):
            continue
        name = info["name"].strip()
        key = fold_name(name)
        if not key:
            continue
        if key in owners:
            raise OperationalError(
                "pronunciation_cast_collision",
                f"{path}: cast IDs {owners[key]!r} and {char_id!r} own names that normalize to the same name {key!r}",
            )
        owners[key], names[char_id] = char_id, name
    return names


def cast_names(project: Path) -> list[str]:
    return sorted(_cast_owners(project).values())


def _variant_error(path: Path, message: str) -> OperationalError:
    return OperationalError("pronunciation_verified_variant", f"{path}: {message}")


def _verified_variants(
    directories: list[Path], sources: list[_Lexicon | None], cast: list[dict[str, str]],
) -> dict[str, str]:
    """Verify explicitly authored same-spoken declarations against both cast owners."""
    source = sources[0]
    if source is None or not source.verified_same_spoken:
        return {}
    # A declaration verifies the owner only in the declaring production. A
    # descendant must supply its own declaration rather than inherit identity.
    result: dict[str, str] = {}
    locations = {directory.resolve(): index for index, directory in enumerate(directories)}
    path = directories[0] / LEXICON_FILE
    for spelling, record in source.verified_same_spoken.items():
        if (
            not isinstance(record, dict)
            or record.keys() != {"owner", "ancestor_project", "ancestor_owner", "canonical"}
            or not all(isinstance(value, str) and value.strip() for value in record.values())
        ):
            raise _variant_error(path, f"invalid verified same-spoken record for {spelling!r}")
        try:
            target = (directories[0] / record["ancestor_project"]).resolve()
        except (ValueError, OSError, RuntimeError) as error:
            raise _variant_error(path, f"invalid ancestor project for {spelling!r}") from error
        ancestor = locations.get(target)
        if ancestor is None or ancestor == 0:
            raise _variant_error(path, f"{spelling!r} must refer to a project in this production's parent chain")
        key, canonical = fold_name(spelling), fold_name(record["canonical"])
        anchor = sources[ancestor]
        approved = {} if anchor is None else {fold_name(name): spoken for name, spoken in anchor.entries.items()}
        if (
            not key or not canonical or key == canonical
            or fold_name(cast[0].get(record["owner"], "")) != key
            or fold_name(cast[ancestor].get(record["ancestor_owner"], "")) != canonical
            or canonical not in approved
        ):
            raise _variant_error(path, f"{spelling!r} must bind both cast display names and an explicit ancestor entry")
        result[key] = _speakable(cast[ancestor][record["ancestor_owner"]], approved[canonical])
    return result


# ##################################################################
# respelling proposal prompt
# Plain-text respellings: lowercase syllable-hyphenated words, never uppercase
# stress markup or individual letter sequences (the engine may spell them).
def build_prompt(names: list[str]) -> str:
    listed = "\n".join(f"- {name}" for name in names)
    return (
        "You are preparing an audiobook pronunciation lexicon for a text-to-speech engine that only "
        "reads plain text (no SSML, no IPA). For each name below, propose ONE respelling that makes an "
        "English TTS voice say it correctly.\n\n"
        "Rules:\n"
        "- Respell with plain English letters, hyphenating syllables, e.g. Menolly -> meh-nol-lee.\n"
        "- Use lowercase syllables; do not capitalize stress or spell individual letters.\n"
        "- Keep every name a plausible spoken word; never use numbers, symbols or phonetic alphabets.\n"
        "- If the plain spelling is already said correctly, repeat it unchanged.\n"
        "- Return ONLY the requested JSON object.\n\n"
        f"Names:\n{listed}"
    )


LEXICON_SCHEMA = {
    "type": "object",
    "properties": {"respellings": {"type": "object", "additionalProperties": {"type": "string"}}},
    "required": ["respellings"],
    "additionalProperties": False,
}


# ##################################################################
# parse respellings
# Tolerant JSON extraction + strict shape validation; the LLM draft is data,
# the deterministic validation decides what is accepted.
def _proposal_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    # Check before dict construction can discard literal duplicate JSON keys.
    _unique_names((name for name, _ in pairs), "pronunciation proposal")
    return dict(pairs)


def parse_respellings(raw: str) -> dict[str, str]:
    text = raw.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError(f"respelling response is not JSON: {bounded_preview(raw)}")
    try:
        data = json.loads(text[start : end + 1], object_pairs_hook=_proposal_object)
    except ValueError as error:
        raise ValueError(f"respelling response is not JSON: {bounded_preview(raw)}") from error
    respellings = data.get("respellings")
    if respellings is None:
        # the model sometimes returns the name->respelling map directly
        respellings = data
    if not isinstance(respellings, dict) or not all(
        isinstance(name, str) and isinstance(respelling, str) for name, respelling in respellings.items()
    ):
        raise ValueError(f"respelling response lacks a string-to-string respellings object: {bounded_preview(raw)}")
    return {name.strip(): respelling.strip() for name, respelling in respellings.items() if name.strip()}


def bounded_preview(raw: str) -> str:
    return raw.strip()[:120].replace("\n", " ")


# ##################################################################
# ensure lexicon
# Idempotent preparation step: an existing lexicon is a pinned decision and is
# returned untouched (no LLM call); a missing one is drafted once from the
# cast and written atomically. Inheritance is resolved at application time, so
# series parents flow through without re-guessing.
def _draft_names(project: Path) -> list[str]:
    names = cast_names(project)
    inherited = effective_lexicon(project)
    return [name for name in names if fold_name(name) not in inherited]


def ensure_lexicon(project: Path, cache_root: Path | str | None = None) -> dict[str, str]:
    project = Path(project)
    path = project / LEXICON_FILE
    existing = _read_lexicon(path)
    if existing is not None:
        resolve_pronunciation(project)
        return existing.entries
    names = _draft_names(project)
    if not names:
        return {}
    prompt = build_prompt(names)
    raw = ask_cached(
        prompt,
        temperature=0.2,
        max_tokens=4096,
        root=cache_root,
        response_schema=LEXICON_SCHEMA if cache_root is None else None,
    )
    proposed = parse_respellings(raw)
    by_fold = {fold_name(name): respelling for name, respelling in proposed.items()}
    entries = {name: by_fold.get(fold_name(name), name) for name in names}
    _validated_entries(entries, path)
    _write_atomic(
        path,
        {
            "format": LEXICON_FORMAT,
            "generated_from": "characters.json",
            "entries": dict(sorted(entries.items())),
        },
    )
    return entries


__all__ = [
    "LEXICON_FILE",
    "LEXICON_FORMAT",
    "LEXICON_SCHEMA",
    "MATCH_VERSION",
    "RENDER_VERSION",
    "bounded_preview",
    "build_prompt",
    "cast_names",
    "compile_matcher",
    "effective_lexicon",
    "ensure_lexicon",
    "fold_name",
    "lexicon_digest",
    "load_entries",
    "parse_respellings",
    "pronounce_text",
]
