"""Cross-character age coherence for the cast plan.

Pure and deterministic, with no LLM. Every planned age is read as an interval
of years (``age_interval``). Verified relationships between characters then
bound the gap between two intervals according to ``RULES``, a versioned
policy table. Explicit, quote-backed age evidence from the text bounds a
character's interval directly; evidence from an earlier book in the same
series may drift by the elapsed time plus a slack.

A violation means no ages inside the two intervals can satisfy the rule. It
carries the feasible interval for each endpoint, so a repair prompt (and a
human) sees the range that would satisfy the evidence. Nothing here clamps an
age: a clamped age is a guess. Callers either re-ask the model or fail closed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# ##################################################################
# age bands
# the one table of band → year range shared by the cast plan and the
# acoustic description check
AGE_BAND_RANGES = {
    "child": (0, 12),
    "teen": (13, 19),
    "young_adult": (20, 34),
    "adult": (25, 49),
    "middle_aged": (40, 64),
    "older": (60, 120),
}
MAX_AGE = 120
UNBOUNDED = (0, MAX_AGE)

_DECADE_WORDS = {
    "twenties": 20, "thirties": 30, "forties": 40, "fifties": 50,
    "sixties": 60, "seventies": 70, "eighties": 80, "nineties": 90,
}
_NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100,
}


# ##################################################################
# numeric age
# a concrete age in the plan's approx_age ("mid 30s", "early 20s", "fifties"),
# or None when no age can be read from it; the highest number wins
def numeric_age(approx_age: str | None) -> int | None:
    if not approx_age:
        return None
    text = approx_age.lower()
    numbers = [int(n) for n in re.findall(r"\d{1,3}", text) if 0 < int(n) <= 110]
    if numbers:
        return max(numbers)
    for word, decade in _DECADE_WORDS.items():
        if word in text:
            return decade + 5
    # a spelled-out age ("nineteen", "twenty-two") is as concrete as "19"
    words = [_number(m.group("num").strip()) for m in _PIECE.finditer(text) if m.group("num")]
    words = [value for value in words if value is not None and 0 < value <= 110]
    return max(words) if words else None


# ##################################################################
# age interval
# [lo, hi] in years for one character: from approx_age where it parses,
# otherwise the band range, otherwise unbounded
def age_interval(approx_age: str | None, age_band: str | None = None) -> tuple[int, int]:
    parsed = parse_age_text(approx_age)
    if parsed is not None:
        return parsed
    return AGE_BAND_RANGES.get(age_band or "", UNBOUNDED)


def _number(token: str) -> int | None:
    if token.isdigit():
        value = int(token)
        return value if 0 <= value <= MAX_AGE else None
    parts = [p for p in re.split(r"[- ]", token) if p]
    if not parts or not all(p in _NUMBER_WORDS for p in parts):
        return None
    return sum(_NUMBER_WORDS[p] for p in parts)


_NUMBER_TOKEN = r"\d{1,3}|(?:" + "|".join(sorted(_NUMBER_WORDS, key=len, reverse=True)) + r")(?:[- ](?:one|two|three|four|five|six|seven|eight|nine))?"
_PIECE = re.compile(
    r"(?<![a-z])(?:(?P<qual>early|mid(?:dle)?|late)[- ]?)?"
    r"(?:(?P<teens>teens?)\b"
    r"|(?P<decade_word>" + "|".join(_DECADE_WORDS) + r")"
    r"|(?P<num>" + _NUMBER_TOKEN + r")(?P<plural>'?s)?(?![a-z])(?P<plus>\s*\+)?)"
)
_LESS = re.compile(r"\b(?:not yet|not|under|younger than|less than|below)\s+(?:quite\s*)?$")
_MORE = re.compile(r"\b(?:over|older than|more than|above|past)\s*$")
_ABOUT = re.compile(r"\b(?:about|around|approximately|roughly|circa|nearly|almost|~)\s*$")
_ELAPSED_AGO = re.compile(r"^\s+(?:[a-z'-]+\s+){0,2}ago\b")
_AGE_UNIT = re.compile(r"^\s*(?:-\s*)?(?:years?|yrs?|turns?|summers?|winters?|months?)\b")


def _span_part(lo: int, hi: int, qual: str | None) -> tuple[int, int]:
    if not qual:
        return lo, hi
    third = (hi - lo) / 3
    if qual == "early":
        return lo, round(lo + third)
    if qual == "late":
        return round(hi - third), hi
    return round(lo + third), round(hi - third)


# ##################################################################
# parse age text
# every age a phrase states, unioned into one interval; None when the text
# states no age at all ("unknown", "elderly", "")
def parse_age_text(text: str | None) -> tuple[int, int] | None:
    if not text:
        return None
    lowered = text.lower().replace("–", "-").replace("—", "-")
    found: list[tuple[int, int]] = []
    for match in _PIECE.finditer(lowered):
        qual = match.group("qual")
        if qual and qual.startswith("mid"):
            qual = "mid"
        before = lowered[: match.start()]
        after = lowered[match.end() :]
        if _ELAPSED_AGO.search(after):
            continue
        if match.group("teens"):
            found.append(_span_part(13, 19, qual))
            continue
        if match.group("decade_word"):
            base = _DECADE_WORDS[match.group("decade_word")]
            found.append(_span_part(base, base + 9, qual))
            continue
        raw_num = match.group("num").strip()
        if raw_num == "one" and not _AGE_UNIT.search(after):
            continue
        value = _number(raw_num)
        if value is None or (value == 0 and not match.group("plural")):
            continue
        if match.group("plural") and value % 10 == 0 and value >= 10:
            lo, hi = _span_part(value, value + 9, qual)
        else:
            lo, hi = value, value
        if match.group("plus"):
            hi = MAX_AGE
        elif _LESS.search(before):
            lo, hi = 0, max(0, value - 1)
        elif _MORE.search(before):
            lo, hi = value + 1, MAX_AGE
        elif _ABOUT.search(before):
            lo, hi = max(0, value - 3), value + 3
        found.append((lo, hi))
    if not found:
        return None
    return min(lo for lo, _ in found), min(MAX_AGE, max(hi for _, hi in found))


# ##################################################################
# policy table
# allowed gap (age of a - age of b, in years) per relation; None = unbounded.
# Soft rules are reported but never repaired or failed on.
POLICY_VERSION = 1
RULES: dict[str, tuple[int | None, int | None]] = {
    "parent_of": (14, 60),
    "grandparent_of": (30, 100),
    "aunt_uncle_of": (-10, 60),
    "sibling_of": (-20, 20),
    "spouse_of": (-30, 30),
    "mentor_of": (0, None),
    "fosterer_of": (0, None),
}
SOFT_RELATIONS = frozenset({"mentor_of", "fosterer_of"})
# an explicit age stated in an earlier book of the series still bounds the
# character later, widened by the elapsed years plus this slack each way
CROSS_BOOK_SLACK = 5


@dataclass(frozen=True)
class Violation:
    """One unsatisfiable age constraint, with the feasible range per id."""

    kind: str  # "relation" | "explicit"
    ids: tuple[str, ...]
    message: str
    feasible: dict[str, tuple[int, int]] = field(default_factory=dict)
    edge: dict | None = None
    evidence: dict | None = None
    soft: bool = False


def _fmt(interval: tuple[int, int]) -> str:
    lo, hi = interval
    return str(lo) if lo == hi else f"{lo}-{hi}"


def _clip(lo: int, hi: int) -> tuple[int, int]:
    return max(0, lo), min(MAX_AGE, hi)


def _stated(entry: dict) -> str:
    approx = entry.get("approx_age")
    return f"approx {approx}" if approx else f"band {entry.get('age_band') or 'unknown'}"


# ##################################################################
# relation check
# one edge between two intervals; returns the violation or None
def check_edge(
    edge: dict, a_entry: dict, b_entry: dict, a_interval: tuple[int, int], b_interval: tuple[int, int]
) -> Violation | None:
    rel = edge["rel"]
    if rel not in RULES:
        return None
    low, high = RULES[rel]
    a_lo, a_hi = a_interval
    b_lo, b_hi = b_interval
    too_small = low is not None and a_hi - b_lo < low
    too_large = high is not None and a_lo - b_hi > high
    if not (too_small or too_large):
        return None
    a_feasible = _clip(b_lo + (low if low is not None else -MAX_AGE), b_hi + (high if high is not None else MAX_AGE))
    b_feasible = _clip(a_lo - (high if high is not None else MAX_AGE), a_hi - (low if low is not None else -MAX_AGE))
    message = (
        f"{edge['a']} {_stated(a_entry)} violates {rel} {edge['b']} ({_fmt(b_interval)}): "
        f"feasible {_fmt(a_feasible)}"
    )
    return Violation(
        kind="relation",
        ids=(edge["a"], edge["b"]),
        message=message,
        feasible={edge["a"]: a_feasible, edge["b"]: b_feasible},
        edge={"a": edge["a"], "rel": rel, "b": edge["b"]},
        soft=rel in SOFT_RELATIONS,
    )


# ##################################################################
# explicit age constraints
# quote-backed age evidence items ({kind: "age", book, chapter, quote, fact})
# turned into per-id intervals for the current book. Only items from the
# current book or an earlier one count: later books never leak backwards.
def explicit_age_constraints(
    items_by_id: dict[str, list[dict]], current_book: str, books: list[str] | None = None, elapsed: dict | None = None
) -> dict[str, list[dict]]:
    order = list(books or [current_book])
    if current_book not in order:
        order.append(current_book)
    position = {book: index for index, book in enumerate(order)}
    here = position[current_book]
    out: dict[str, list[dict]] = {}
    for char_id, items in items_by_id.items():
        for item in items or []:
            if not isinstance(item, dict) or item.get("kind") != "age":
                continue
            book = str(item.get("book") or current_book)
            if book not in position or position[book] > here:
                continue
            interval = parse_age_text(str(item.get("fact") or "")) or parse_age_text(str(item.get("quote") or ""))
            if interval is None:
                continue
            earlier = position[book] < here
            years = int((elapsed or {}).get(book, 0)) if earlier else 0
            if earlier:
                interval = _clip(interval[0] - CROSS_BOOK_SLACK, interval[1] + years + CROSS_BOOK_SLACK)
            out.setdefault(char_id, []).append(
                {
                    "interval": interval,
                    "book": book,
                    "chapter": item.get("chapter"),
                    "quote": item.get("quote"),
                    "earlier": earlier,
                }
            )
    return _collapse_timeline_constraints(out)


def _collapse_timeline_constraints(out: dict[str, list[dict]]) -> dict[str, list[dict]]:
    """A character who ages DURING one book (Jaxom: 14 in chapter 5, early 20s in chapter 11,
    early 30s in chapter 20) produces disjoint same-book intervals that no single casting age
    can satisfy. Those constraints are timeline-ordered, not simultaneous: the binding
    constraint is the LATEST chapter's evidence (the age the voice grows into). Superseded
    earlier items are dropped from enforcement but recorded on the surviving item for
    provenance. Overlapping same-book evidence is simultaneous and kept unchanged, so a
    genuinely contradictory same-time statement still fails closed."""
    collapsed: dict[str, list[dict]] = {}
    for char_id, items in out.items():
        by_book: dict[str, list[dict]] = {}
        for entry in items:
            by_book.setdefault(entry["book"], []).append(entry)
        kept: list[dict] = []
        for book_items in by_book.values():
            intervals = [entry["interval"] for entry in book_items]
            simultaneous = all(
                _overlap(first, second)
                for index, first in enumerate(intervals)
                for second in intervals[index + 1 :]
            )
            if simultaneous or len(book_items) == 1:
                kept.extend(book_items)
                continue

            def chapter_order(entry: dict) -> tuple:
                match = re.match(r"(\d+)", str(entry.get("chapter") or ""))
                return (0, int(match.group(1))) if match else (1, 0)

            latest_entry = max(book_items, key=chapter_order)
            latest = dict(latest_entry)
            latest["timeline_superseded"] = [
                {"chapter": entry.get("chapter"), "quote": entry.get("quote"), "interval": entry["interval"]}
                for entry in book_items
                if entry is not latest_entry
            ]
            kept.append(latest)
        collapsed[char_id] = kept
    return collapsed


def _overlap(first: tuple[int, int], second: tuple[int, int]) -> bool:
    return first[0] <= second[1] and second[0] <= first[1]


# ##################################################################
# intervals for a plan
# planned ids from their plan row; unplanned relatives from explicit evidence
def plan_intervals(characters: dict, explicit: dict[str, list[dict]] | None = None) -> dict[str, tuple[int, int]]:
    intervals = {
        char_id: age_interval(entry.get("approx_age"), entry.get("age_band"))
        for char_id, entry in characters.items()
        if isinstance(entry, dict)
    }
    for char_id, items in (explicit or {}).items():
        if char_id in intervals:
            continue
        lo, hi = UNBOUNDED
        for item in items:
            lo, hi = max(lo, item["interval"][0]), min(hi, item["interval"][1])
        if lo <= hi:
            intervals[char_id] = (lo, hi)
    return intervals


# ##################################################################
# check
# every age violation in a plan: verified relationship edges plus explicit
# age evidence. An edge constrains nothing until both endpoints have an interval.
def check(characters: dict, edges: list[dict], explicit: dict[str, list[dict]] | None = None) -> list[Violation]:
    intervals = plan_intervals(characters, explicit)
    violations: list[Violation] = []
    for char_id, items in (explicit or {}).items():
        entry = characters.get(char_id)
        if not isinstance(entry, dict):
            continue
        planned = intervals[char_id]
        for item in items:
            if _overlap(planned, item["interval"]):
                continue
            scope = "earlier book" if item["earlier"] else "this book"
            violations.append(
                Violation(
                    kind="explicit",
                    ids=(char_id,),
                    message=(
                        f"{char_id} {_stated(entry)} contradicts explicit age evidence "
                        f"({scope} {item['book']} {item.get('chapter') or ''}: {item.get('quote')!r}): "
                        f"feasible {_fmt(item['interval'])}"
                    ),
                    feasible={char_id: item["interval"]},
                    evidence={key: item.get(key) for key in ("book", "chapter", "quote")},
                )
            )
    # explicit stated-age evidence outranks relationship-inferred age: a stated age is direct
    # textual evidence, while a parent/child age gap is an inference from a relationship edge
    # that may itself be mis-extracted (White Dragon: 'Brekke and I did most of our baking
    # here' produced a parent_of edge that contradicts Sharra's stated mid-20s age). When an
    # edge constraint conflicts with an endpoint's explicit evidence, the edge is dropped for
    # that endpoint and the supersession is recorded on the violation list as a soft note —
    # never silently.
    explicit_intervals: dict[str, list[tuple[int, int]]] = {}
    for char_id, items in (explicit or {}).items():
        explicit_intervals[char_id] = [item["interval"] for item in items]
    for edge in edges:
        a, b = edge.get("a"), edge.get("b")
        if a not in intervals or b not in intervals or (a not in characters and b not in characters):
            continue
        violation = check_edge(edge, characters.get(a, {}), characters.get(b, {}), intervals[a], intervals[b])
        if violation is None:
            continue
        superseded = False
        # supersede only on the PARENT side of a parent_of edge, and only when the parent's
        # stated age is entirely BELOW the edge's minimum — the edge over-aged the parent
        # (sharra: stated mid-20s vs parent feasible 57+). A stated age ABOVE the edge's
        # maximum, or any conflict on the CHILD side, is biologically impossible and must
        # still fail closed (an 80-year-old mother of a 14-year-old).
        parent = a if edge.get("rel") == "parent_of" else None
        if parent is not None:
            stated = explicit_intervals.get(parent)
            edge_feasible = violation.feasible.get(parent)
            if stated and edge_feasible is not None and all(
                stated_interval[1] < edge_feasible[0] for stated_interval in stated
            ):
                superseded = True
        if superseded:
            violations.append(
                Violation(
                    kind="edge_superseded",
                    ids=(a, b),
                    message=(
                        f"relationship edge {a} {edge.get('rel')} {b} dropped: its age constraint "
                        "contradicts explicit stated-age evidence"
                    ),
                    soft=True,
                )
            )
            continue
        violations.append(violation)
    return violations


def hard(violations: list[Violation]) -> list[Violation]:
    return [v for v in violations if not v.soft]


# ##################################################################
# re-ask targets
# which planned ids a repair should re-decide: an explicit-evidence violation
# names its own id; for a relation the endpoint with weaker age evidence is
# re-asked (both when equal). An id whose plan agrees with explicit textual
# evidence is never the one re-asked.
_AGE_FACT = re.compile(r"(?i)\b(?:\d{1,3}|age[d]?|years?|old|young|teen\w*|child|adult|elder\w*|aged|turns)\b")


def _age_strength(entry: dict, char_id: str, explicit: dict[str, list[dict]]) -> int:
    if explicit.get(char_id):
        return 3
    sources = {e.get("source") for e in entry.get("evidence", []) if _AGE_FACT.search(str(e.get("fact") or ""))}
    if "metadata" in sources:
        return 2
    if "bio" in sources:
        return 1
    return 0


def reask_targets(characters: dict, violations: list[Violation], explicit: dict[str, list[dict]] | None = None) -> list[str]:
    explicit = explicit or {}
    targets: list[str] = []
    for violation in hard(violations):
        planned = [i for i in violation.ids if i in characters]
        if violation.kind == "relation" and len(planned) == 2:
            strengths = {i: _age_strength(characters[i], i, explicit) for i in planned}
            weakest = min(strengths.values())
            planned = [i for i in planned if strengths[i] == weakest]
        for char_id in planned:
            if char_id not in targets:
                targets.append(char_id)
    return targets


# ##################################################################
# relation lines
# "mother of menolly (teen, about early teens)" for profile blocks: the
# relative's planned age travels with the relation so a one-at-a-time
# description call still sees its cast context
_LABELS = {
    "parent_of": {"female": "mother", "male": "father", "": "parent"},
    "grandparent_of": {"female": "grandmother", "male": "grandfather", "": "grandparent"},
    "aunt_uncle_of": {"female": "aunt", "male": "uncle", "": "aunt/uncle"},
    "sibling_of": {"female": "sister", "male": "brother", "": "sibling"},
    "spouse_of": {"female": "wife", "male": "husband", "": "spouse"},
    "mentor_of": {"": "mentor"},
    "fosterer_of": {"female": "foster-mother", "male": "foster-father", "": "fosterer"},
    "employer_of": {"": "employer"},
}
_INVERSE_LABELS = {
    "parent_of": {"female": "daughter", "male": "son", "": "child"},
    "grandparent_of": {"female": "granddaughter", "male": "grandson", "": "grandchild"},
    "aunt_uncle_of": {"female": "niece", "male": "nephew", "": "niece/nephew"},
    "sibling_of": {"female": "sister", "male": "brother", "": "sibling"},
    "spouse_of": {"female": "wife", "male": "husband", "": "spouse"},
    "mentor_of": {"": "apprentice"},
    "fosterer_of": {"": "fosterling"},
    "employer_of": {"": "employee"},
}


def relation_label(rel: str, gender: str | None, inverse: bool = False) -> str:
    table = (_INVERSE_LABELS if inverse else _LABELS).get(rel, {"": rel})
    return table.get(gender or "", table.get("", rel)) if gender in ("male", "female") else table.get("", rel)


def _age_phrase(entry: dict | None, stated: list[dict] | None = None) -> str:
    if not isinstance(entry, dict):
        if stated:
            return "stated age " + _fmt(plan_intervals({}, {"x": stated}).get("x", UNBOUNDED))
        return "age not planned"
    band = entry.get("age_band") or "unknown"
    approx = entry.get("approx_age")
    return f"{band}, about {approx}" if approx else band


def relation_lines(
    characters: dict, edges: list[dict], char_id: str, explicit: dict[str, list[dict]] | None = None
) -> list[str]:
    own_gender = (characters.get(char_id) or {}).get("gender")
    lines: list[str] = []
    for edge in edges:
        if edge.get("a") == char_id:
            label, other = relation_label(edge["rel"], own_gender), edge["b"]
        elif edge.get("b") == char_id:
            label, other = relation_label(edge["rel"], own_gender, inverse=True), edge["a"]
        else:
            continue
        lines.append(f"{label} of {other} ({_age_phrase(characters.get(other), (explicit or {}).get(other))})")
    return lines
