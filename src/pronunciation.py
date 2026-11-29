"""Production pronunciation lexicon: consistent spoken name renderings.

The lexicon is a per-production, human-editable ``pronunciation.json``:
``{name: respelling}``. It is drafted ONCE from the cast through the central
LLM (``src.llm``), inherited through ``series.json`` parents (child entries
override), and thereafter never regenerated — an approved entry is a pinned
decision. Respellings are applied ONLY to the text handed to the TTS engine at
the audio choke point (``src.audio_synth.plan_chapter``); canonical script
JSONL and timeline display text always keep the author's spelling.

Name matching is deterministic and total: NFKC + casefold + U+2019/'/U+02BC
apostrophe folding (so ``T'gellan`` and ``T\u2019gellan`` share one entry),
longest-match-first, whole Unicode word boundaries, possessive suffixes kept
outside the replacement, and single-pass replacement (respellings are never
re-matched). Colliding normalized keys fail closed rather than picking an
arbitrary winner.

The content digest (``lexicon_digest``) is computed from the actual edited
file bytes plus the matching/rendering algorithm version, so any human edit
changes every derived cache identity BEFORE any cache shortcut. A production
with no lexicon digest to exactly "" and behaves byte-identically to a
lexicon-free pipeline.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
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
MATCH_VERSION = "pronounce-match-v1"
RENDER_VERSION = "pronounce-render-v1"

# ##################################################################
# name normalization
# Apostrophe variants share one identity; NFKC handles typographic drift.
_APOSTROPHES = "\u2019\u02bc`"
_POSSESSIVE = re.compile(r"^(.*?)(['\u2019\u02bc]s)$", re.IGNORECASE | re.DOTALL)
_MAX_PARENT_DEPTH = 32


# ##################################################################
# fold name
# One canonical string per name: NFKC, apostrophe folding, whitespace collapse,
# casefold. Matching and collision detection both key on this.
def fold_name(name: str) -> str:
    folded = unicodedata.normalize("NFKC", name)
    for mark in _APOSTROPHES:
        folded = folded.replace(mark, "'")
    return re.sub(r"\s+", " ", folded.strip()).casefold()


# ##################################################################
# lexicon digest
# sha256 of the actual file bytes plus the algorithm versions; "" when the
# production has no lexicon so lexicon-free pipelines bind exactly as before.
def lexicon_digest(project: Path) -> str:
    path = Path(project) / LEXICON_FILE
    if not path.is_file():
        return ""
    digest = hashlib.sha256()
    digest.update(MATCH_VERSION.encode("utf-8"))
    digest.update(b"\0")
    digest.update(RENDER_VERSION.encode("utf-8"))
    digest.update(b"\0")
    digest.update(path.read_bytes())
    return digest.hexdigest()


# ##################################################################
# write lexicon atomically
# a crash mid-write can never leave a torn lexicon behind
def _write_atomic(path: Path, document: dict) -> None:
    partial = path.with_suffix(f"{path.suffix}.partial")
    partial.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    partial.replace(path)


def _read_document(path: Path) -> dict:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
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
    return document


# ##################################################################
# validated entries
# Structural + collision validation of one entry map. Colliding normalized
# keys (T'gellan vs T\u2019gellan) fail closed: the human resolves them.
def _validated_entries(entries: dict[str, str], where: Path) -> dict[str, str]:
    seen: dict[str, str] = {}
    for name, respelling in entries.items():
        if not name.strip() or not respelling.strip():
            raise OperationalError(
                "pronunciation_lexicon_entry_empty", f"{where}: empty name or respelling for {name!r}"
            )
        key = fold_name(name)
        if key in seen:
            raise OperationalError(
                "pronunciation_lexicon_collision",
                f"{where}: {name!r} and {seen[key]!r} normalize to the same name; merge them",
            )
        seen[key] = name
    return dict(entries)


def load_entries(project: Path) -> dict[str, str]:
    """This production's own lexicon entries (no inheritance); {} when absent."""
    path = Path(project) / LEXICON_FILE
    if not path.is_file():
        return {}
    return _validated_entries(_read_document(path).get("entries", {}), path)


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
        if parent in seen or len(chain) >= _MAX_PARENT_DEPTH:
            raise OperationalError(
                "pronunciation_series_cycle", f"series parent chain loops or exceeds {_MAX_PARENT_DEPTH}: {parent}"
            )
        seen.add(parent)
        chain.append(parent)
        current = parent


# ##################################################################
# effective lexicon
# Inherited entries first (nearest parent wins), then this production's own
# entries override them. One effective spelling per name within the production.
def effective_lexicon(project: Path) -> dict[str, str]:
    merged: dict[str, str] = {}
    for parent in _parent_chain(project):
        for name, respelling in load_entries(parent).items():
            merged.setdefault(fold_name(name), respelling)
    for name, respelling in load_entries(project).items():
        merged[fold_name(name)] = respelling
    return merged


# ##################################################################
# matcher compilation
# Longest-match-first alternation over name words; boundaries are the Python
# \b word rules (apostrophes/hyphens are non-word, exactly the behavior the
# findings specify: Pern never matches inside Pernese).
def _pattern_for(names: list[str]) -> re.Pattern | None:
    folded = sorted({fold_name(name) for name in names if name.strip() and fold_name(name)}, key=len, reverse=True)
    if not folded:
        return None
    alternation = "|".join(re.escape(name) for name in folded)
    return re.compile(rf"\b(?:{alternation})\b", re.IGNORECASE)


def compile_matcher(names: list[str]) -> re.Pattern | None:
    return _pattern_for(names)


# ##################################################################
# pronounce text
# Render one text with the production's effective lexicon. Matching runs on a
# length-preserving folded copy (NFKC + apostrophe fold + casefold); the
# rebuilt string is assembled from the ORIGINAL text, so only matched names
# are replaced — every other byte, including curly apostrophes in
# possessives, survives exactly. Single pass: replacements are never
# re-matched. Fixed approved replacement casing regardless of source casing.
def pronounce_text(text: str, project: Path) -> str:
    entries = effective_lexicon(project)
    if not entries:
        return text
    pattern = compile_matcher(list(entries))
    if pattern is None:
        return text
    folded = _fold_for_matching(text)
    if len(folded) != len(text):
        # pathological NFKC length change: fall back to matching the raw text
        # rather than risk misaligned replacement spans.
        folded = text

    def replace(match: re.Match) -> str:
        matched_folded = match.group(0)
        suffix = ""
        base = matched_folded
        possessive = _POSSESSIVE.match(matched_folded)
        if possessive and possessive.group(1):
            # "T'gellan's" -> replace "T'gellan", keep the possessive suffix;
            # a bare "'s" (name = s) never strips.
            base = possessive.group(1)
            suffix = matched_folded[len(base) :]
        respelling = entries.get(base)
        if respelling is None:
            return match.group(0)
        return respelling + suffix

    out: list[str] = []
    cursor = 0
    for match in pattern.finditer(folded):
        out.append(text[cursor : match.start()])
        out.append(replace(match))
        cursor = match.end()
    out.append(text[cursor:])
    return "".join(out)


# ##################################################################
# fold for matching
# A length-preserving folded copy of the text for span-accurate matching:
# apostrophe variants fold to "'", casefolds to lowercase. When a rare NFKC
# mapping changes string length the caller falls back to the raw text.
def _fold_for_matching(text: str) -> str:
    folded = text
    for mark in _APOSTROPHES:
        folded = folded.replace(mark, "'")
    return folded.casefold()


# ##################################################################
# cast names
# Every display name in characters.json except the narrator; deterministic
# order so prompts and recordings are stable.
def cast_names(project: Path) -> list[str]:
    path = Path(project) / "characters.json"
    if not path.is_file():
        raise OperationalError("pronunciation_cast_missing", f"no characters.json in {project}")
    try:
        characters = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise OperationalError("pronunciation_cast_unreadable", f"characters.json unreadable in {project}") from error
    names = {
        info["name"].strip()
        for char_id, info in characters.items()
        if isinstance(info, dict) and isinstance(info.get("name"), str) and info["name"].strip() and char_id != "narrator"
    }
    return sorted(names)


# ##################################################################
# respelling proposal prompt
# Breeze-style plain-text respellings: syllable-hyphenated, stressed syllable
# in CAPS. One name per entry; never a phonetic alphabet the engine can't read.
def build_prompt(names: list[str]) -> str:
    listed = "\n".join(f"- {name}" for name in names)
    return (
        "You are preparing an audiobook pronunciation lexicon for a text-to-speech engine that only "
        "reads plain text (no SSML, no IPA). For each name below, propose ONE respelling that makes an "
        "English TTS voice say it correctly.\n\n"
        "Rules:\n"
        "- Respell with plain English letters, hyphenating syllables, e.g. Menolly -> MEH-nol-lee.\n"
        "- Capitalize the stressed syllable.\n"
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
def parse_respellings(raw: str) -> dict[str, str]:
    text = raw.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError(f"respelling response is not JSON: {bounded_preview(raw)}")
    try:
        data = json.loads(text[start : end + 1])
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
def ensure_lexicon(project: Path, cache_root: Path | str | None = None) -> dict[str, str]:
    project = Path(project)
    path = project / LEXICON_FILE
    if path.is_file():
        return load_entries(project)
    names = cast_names(project)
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
