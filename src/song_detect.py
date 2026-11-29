"""Song / sung-lyric detection for the audiobook script generator.

Two stages, run on the chapter text *before* span classification:

* **Stage 1** (:func:`find_candidates`) — a deterministic, deliberately
  over-selecting finder: a candidate is a run of >= ``MIN_LINES`` consecutive
  short "lyric" paragraphs (split on blank lines) where each paragraph is a
  single short line. Dialogue exchanges and stage directions also match, so
  stage 1 only nominates.
* **Stage 2** (:func:`confirm`) — one small LLM confirmation per candidate that
  returns ``is_song`` plus metadata (title, singer, style). Confirmed songs
  become ``{"<singer>": {"song": {lyrics, style, song_id, title}}}`` script
  entries; rejected candidates are left to the normal narrator/character
  classifier.

The exact-source-coverage validator still passes because a song entry carries
the source words verbatim in ``lyrics`` (``normalized_words`` ignores
punctuation and line breaks).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

# Bump when the deterministic finder changes so cached scripts regenerate.
DETECTOR_VERSION = 1

MIN_LINES = 4
MAX_WORDS_PER_LINE = 12
MAX_CHARS_PER_LINE = 70

# "Chapter 1", "Chapter Two", "Prologue" etc. — trimmed from a candidate head.
_HEADING_RE = re.compile(r"^\s*(chapter|prologue|epilogue|part)\b", re.IGNORECASE)
_OPEN_QUOTE = "“‘\"'"


@dataclass(frozen=True)
class Candidate:
    """A stage-1 song candidate: the verbatim source text and its line span."""

    text: str  # source text of the block, verbatim, first line .. last line
    lines: tuple[str, ...]
    start: int  # char offset of the first line in the chapter
    end: int  # char offset just past the last line


def _is_lyric_line(paragraph: str) -> bool:
    text = paragraph.strip()
    if not text:
        return False
    if len(text) > MAX_CHARS_PER_LINE:
        return False
    if len(text.split()) > MAX_WORDS_PER_LINE:
        return False
    # reject multi-sentence prose: an internal sentence end followed by a new
    # capitalised clause. A single short sentence/fragment (even ending in a
    # period) is kept — stage 1 deliberately over-selects; stage 2 confirms.
    return not re.search(r"[.!?]\s+[A-Z“\"']", text)


def _trim_leading_heading(paragraphs: list[tuple[str, int, int]]) -> list[tuple[str, int, int]]:
    while paragraphs and (_HEADING_RE.match(paragraphs[0][0].strip()) or not paragraphs[0][0].strip()):
        paragraphs = paragraphs[1:]
    return paragraphs


def find_candidates(chapter_text: str) -> list[Candidate]:
    """Return stage-1 candidate blocks (over-selected; stage 2 confirms)."""
    # split into paragraphs on blank lines, keeping their char offsets.
    paragraphs: list[tuple[str, int, int]] = []  # (text, start, end)
    pos = 0
    for raw in re.split(r"\n\s*\n", chapter_text):
        idx = chapter_text.find(raw, pos)
        if idx < 0:
            idx = pos
        paragraphs.append((raw, idx, idx + len(raw)))
        pos = idx + len(raw)

    candidates: list[Candidate] = []
    i = 0
    n = len(paragraphs)
    while i < n:
        text, start, _end = paragraphs[i]
        stripped = text.strip()
        # start a run at a lyric line, dropping a leading heading/open quote.
        probe = stripped.lstrip(_OPEN_QUOTE).strip()
        if not _is_lyric_line(probe) or _HEADING_RE.match(stripped):
            i += 1
            continue
        run: list[tuple[str, int, int]] = [(text, start, paragraphs[i][2])]
        j = i + 1
        while j < n:
            nxt = paragraphs[j][0].strip().lstrip(_OPEN_QUOTE).strip()
            if _is_lyric_line(nxt):
                run.append(paragraphs[j])
                j += 1
            else:
                break
        line_paragraphs = _trim_leading_heading(list(run))
        if len(line_paragraphs) >= MIN_LINES:
            block_start = line_paragraphs[0][1]
            block_end = line_paragraphs[-1][2]
            block_text = chapter_text[block_start:block_end]
            candidates.append(
                Candidate(
                    text=block_text,
                    lines=tuple(p[0].strip() for p in line_paragraphs),
                    start=block_start,
                    end=block_end,
                )
            )
        i = j if j > i else i + 1
    return candidates


def _normalize_block(text: str) -> str:
    """Collapse a candidate block to its words for source matching."""
    return re.sub(r"\s+", " ", text).strip()


def _clean_lyrics(lines: tuple[str, ...]) -> str:
    """Join candidate lines into singable lyrics, stripping wrapping quotes."""
    cleaned = []
    for line in lines:
        line = line.strip().strip(_OPEN_QUOTE + "”’")
        cleaned.append(line)
    return "\n".join(cleaned)


def build_confirm_prompt(candidate: Candidate, singer_ids: list[str]) -> str:
    """The exact stage-2 prompt for a candidate (stable, content-addressable)."""
    listing = "\n".join(candidate.lines)
    return (
        "A passage from a novel follows. Decide whether it is a poem or song "
        "written in verse — lines of poetry, a ballad, a rhyme, or words a "
        "character sings or recites aloud — as opposed to ordinary spoken "
        "dialogue between characters or plain narration. Verse (short rhythmic "
        "lines, stanzas, rhyme) counts as a song even if the passage does not "
        "say who sings it. A back-and-forth of quoted speech is NOT a song.\n\n"
        "Passage:\n"
        f"{listing}\n\n"
        "Reply with a single JSON object and nothing else: "
        '{"is_song": true|false, "title": "<short title>", '
        '"singer": "<character who performs it, or narrator>", '
        '"style": "<genre, voice, instrument, tempo>"}. '
        "Valid singer ids include: " + ", ".join(singer_ids) + "."
    )


def parse_confirm(raw: str) -> dict | None:
    """Parse a stage-2 confirmation reply into metadata, or None if not a song.

    Pure function over the model's text so it can be exercised against a real
    recorded reply without any network.
    """
    try:
        data = json.loads(raw)
    except (ValueError, TypeError):
        # tolerate a JSON object embedded in prose
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not match:
            return None
        try:
            data = json.loads(match.group(0))
        except (ValueError, TypeError):
            return None
    if not isinstance(data, dict) or not data.get("is_song"):
        return None
    return {
        "title": str(data.get("title") or "Song").strip() or "Song",
        "singer": str(data.get("singer") or "narrator").strip() or "narrator",
        "style": str(data.get("style") or "gentle folk ballad, solo voice").strip(),
    }


async def confirm(candidate: Candidate, singer_ids: list[str], cache_root: Path | None = None) -> dict | None:
    """Stage-2 LLM confirmation. Returns metadata dict or None if not a song.

    The reply comes from the real model through the content-addressed
    record/replay cache (``cache_root``): a test points it at a committed
    recordings directory so the confirmation is replayed with zero network;
    production passes ``cache_root=None`` and is always live.
    """
    from src.casting_llm import ask_cached_async

    prompt = build_confirm_prompt(candidate, singer_ids)
    try:
        # no response_schema: the primary endpoint does not support structured
        # output (HTTP 501); the prompt already requests JSON and parse_confirm
        # tolerates a JSON object embedded in prose.
        raw = await ask_cached_async(prompt, root=cache_root, max_tokens=200)
    except (RuntimeError, OSError):
        # LLM transport/route failure: treat as "not confirmed" rather than fail
        # the whole chapter; the block is then narrated normally.
        return None
    return parse_confirm(raw)


async def detect_songs(chapter_text: str, singer_ids: list[str], cache_root: Path | None = None) -> list[dict]:
    """Find and confirm songs, returning resolved song entries.

    Each entry is ``{"span": (start, end), "singer", "title", "style",
    "lyrics"}`` where ``span`` are char offsets into ``chapter_text`` and
    ``lyrics`` are the verbatim (quote-stripped) source words. ``cache_root``
    routes the stage-2 confirmation through the record/replay cache.
    """
    resolved: list[dict] = []
    for candidate in find_candidates(chapter_text):
        meta = await confirm(candidate, singer_ids, cache_root=cache_root)
        if meta is None:
            continue
        resolved.append(
            {
                "span": (candidate.start, candidate.end),
                "singer": meta["singer"],
                "title": meta["title"],
                "style": meta["style"],
                "lyrics": _clean_lyrics(candidate.lines),
            }
        )
    return resolved
