"""Verified character relationships and typed, quote-backed evidence.

Character analysis asks the chapter model for ``relations`` (closed enum),
``mentioned`` (people who never speak but are named) and ``evidence``
(typed statements, e.g. an explicit age). Nothing the model returns is
trusted as-is. A relation or evidence item is kept only when its quote occurs
literally in the chapter text and the quote names the people it is about.
Rejected items go to the recovery ledger and are never guessed at.

Every evidence item uses one provenance shape,
``{"kind", "book", "chapter", "quote", "fact"?}``, the same shape the series
biography uses. That lets a later evidence kind (speaking-voice clues, for
example) travel the same path with no special case.

Persisted as ``relationships.json`` beside ``characters.json``, which stays a
pure ``{id: character}`` map for every consumer that iterates it:

    {"version": 1, "book": "<production>",
     "edges": [{"a", "rel", "b", "evidence": [item, ...≤3], "source": "text"}],
     "mentioned": {id: {"name"}},
     "evidence": {id: [item, ...]}}
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path

RELATIONSHIPS_NAME = "relationships.json"
VERSION = 1
RELATIONS = (
    "parent_of",
    "sibling_of",
    "spouse_of",
    "grandparent_of",
    "aunt_uncle_of",
    "mentor_of",
    "fosterer_of",
    "employer_of",
)
SYMMETRIC = frozenset({"sibling_of", "spouse_of"})
# Typed per-character evidence kinds that analysis may extract. The schema is
# generic, so a new kind only needs adding here plus its prompt wording.
EVIDENCE_KINDS = ("age",)
MAX_QUOTES = 3
MAX_QUOTE_CHARS = 400
NARRATOR_IDS = frozenset({"narrator"})
_POSSESSIVES = re.compile(r"(?i)\b(?:her|his|my|their|your|our|its)\b")
_SUBJECT_PRONOUNS = re.compile(r"(?i)\b(?:she|he|i|they|you|her|his|him|my|me|their|them)\b")
_ID = re.compile(r"^[a-z0-9][a-z0-9_]*$")
_STOP_WORDS = frozenset({"the", "old", "young", "master", "mistress", "lord", "lady", "sir", "of", "and"})


# ##################################################################
# text normalisation
# whitespace, curly quotes and apostrophes, and case folded so a quote
# copied by the model matches the source it was copied from
def normalize_text(text: str) -> str:
    folded = unicodedata.normalize("NFKC", text)
    for curly, plain in (("\u2019", "'"), ("\u2018", "'"), ("\u201c", '"'), ("\u201d", '"'), ("\u2014", "-"), ("\u2013", "-")):
        folded = folded.replace(curly, plain)
    return re.sub(r"\s+", " ", folded).strip().casefold()


def quote_in_text(quote: str, text: str) -> bool:
    needle = normalize_text(quote).strip(" \"'")
    return bool(needle) and needle in normalize_text(text)


# ##################################################################
# name forms
# the whole-word name tokens one id may be named by in a quote: its id
# parts and display-name words, minus titles and filler
def name_forms(char_id: str, names: list[str]) -> set[str]:
    forms: set[str] = set()
    for source in [char_id.replace("_", " "), *names]:
        for word in re.findall(r"[\w']+", normalize_text(source)):
            word = word.strip("'")
            if len(word) >= 3 and word not in _STOP_WORDS:
                forms.add(word)
    return forms


def _names_in(quote: str, forms: set[str]) -> bool:
    words = set(re.findall(r"[\w']+", normalize_text(quote)))
    words |= {w.removesuffix("'s") for w in words}
    return bool(forms & words)


# ##################################################################
# kinship direction
# A one-named kinship quote states its direction through grammar. In
# apposition ("her mother, Mavi") the named person IS the kin noun; when the
# named person comes first and the kin phrase follows later in the clause
# ("Nell was trying to get her mother's leg out"), the possessive refers back
# to the named person, who is therefore the OTHER side of the kin noun.
_PARENT_NOUNS = r"mother|father|mum|mam|mom|dad|da|ma|pa|parent|grandmother|grandfather|grandmum|grandma|grandpa|granny|grandparent"
_CHILD_NOUNS = r"daughter|son|child|boy|girl|grandson|granddaughter|grandchild"
_KIN_PHRASE = re.compile(rf"\b(?:her|his|their)\s+(?P<noun>{_PARENT_NOUNS}|{_CHILD_NOUNS})(?:'s)?\b")


def _named_role(quote: str, forms: set[str]) -> str | None:
    """'parent' or 'child' when the grammar of a one-named quote fixes the named person's side."""
    text = normalize_text(quote)
    kin = list(_KIN_PHRASE.finditer(text))
    names = [m for m in re.finditer(r"[\w']+", text) if m.group().removesuffix("'s") in forms]
    if len(kin) != 1 or not names:
        return None
    phrase, noun_is_parent = kin[0], re.fullmatch(_PARENT_NOUNS, kin[0].group("noun")) is not None
    for name in names:
        between = text[name.end():phrase.start()] if name.end() <= phrase.start() else text[phrase.end():name.start()]
        if re.fullmatch(r"[\s,;:()\-\"']*", between):
            return "parent" if noun_is_parent else "child"
    if all(name.end() <= phrase.start() for name in names) and not re.search(r"[.!?;]", text[names[-1].end():phrase.start()]):
        return "child" if noun_is_parent else "parent"
    return None


# ##################################################################
# chapter verification
# the deterministic gate over one chapter's model output; returns the kept
# items and the rejected ones with their reason code
def _known_names(parsed: dict, extra_names: dict[str, list[str]]) -> dict[str, list[str]]:
    names: dict[str, list[str]] = {k: list(v) for k, v in extra_names.items()}
    for section in ("characters", "mentioned"):
        entries = parsed.get(section)
        if not isinstance(entries, dict):
            continue
        for char_id, info in entries.items():
            if isinstance(char_id, str) and isinstance(info, dict) and isinstance(info.get("name"), str):
                names.setdefault(char_id, []).append(info["name"])
            elif isinstance(char_id, str):
                names.setdefault(char_id, [])
    return names


def _clean_quote(value) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    return value.strip()[:MAX_QUOTE_CHARS]


def _verify_relation(item, text: str, names: dict[str, list[str]]) -> tuple[dict | None, str]:
    if not isinstance(item, dict):
        return None, "relation_malformed"
    a, rel, b = item.get("subject"), item.get("relation"), item.get("object")
    quote = _clean_quote(item.get("quote"))
    if not all(isinstance(v, str) and _ID.match(v) for v in (a, b)) or not isinstance(rel, str):
        return None, "relation_malformed"
    if rel not in RELATIONS:
        return None, "relation_kind_unknown"
    if a == b or a in NARRATOR_IDS or b in NARRATOR_IDS:
        return None, "relation_malformed"
    if a not in names or b not in names:
        return None, "relation_endpoint_unknown"
    if quote is None or not quote_in_text(quote, text):
        return None, "relation_unverified"
    a_named = _names_in(quote, name_forms(a, names[a]))
    b_named = _names_in(quote, name_forms(b, names[b]))
    if not (a_named or b_named):
        return None, "relation_unverified"
    if not (a_named and b_named) and not _POSSESSIVES.search(quote):
        return None, "relation_unverified"
    if rel in _DIRECTED_EXCLUSIVE and a_named != b_named:
        role = _named_role(quote, name_forms(a, names[a]) if a_named else name_forms(b, names[b]))
        claimed = "parent" if a_named else "child"
        if role is not None and role != claimed:
            return None, "relation_direction_contradicted"
    if rel in SYMMETRIC and b < a:
        a, b = b, a
    return {"a": a, "rel": rel, "b": b, "quote": quote}, ""


_FIRST_PERSON_PAST = re.compile(r"\b(?:i|we)\s+(?:was|were|had been)\b")
# Narrated past ages: a past-perfect age ("She had been eleven"), an age tied
# to an earlier moment ("was eleven when", "at eleven"), or one dated back in
# time ("twelve years ago"). Plain narrative past tense ("She was perhaps
# thirty.") is how a past-tense book states a CURRENT age and is kept.
_NARRATED_PAST = re.compile(
    r"\bhad been\s+(?:\w+\s+){0,2}?(?:\d{1,3}|[a-z]+teen|[a-z]+ty|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\b"
    r"|\b(?:was|were)\s+(?:only\s+|just\s+|barely\s+)?(?:\d{1,3}|[a-z]+teen|[a-z]+ty|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)(?:\s+years?\s+old)?\s*,?\s+when\b"
    r"|\bat (?:the age of\s+)?(?:\d{1,3}|[a-z]+teen|[a-z]+ty|ten|eleven|twelve)\b(?!\s*(?:o'clock|paces|feet|yards|miles|steps))"
    r"|\byears? ago\b|\bas a (?:child|girl|boy)\b"
)


def _past_age(quote: str, text: str) -> bool:
    """True when the quote states an age the subject HAD, not the age they have now."""
    needle = normalize_text(quote)
    if _NARRATED_PAST.search(needle):
        return True
    if not _FIRST_PERSON_PAST.search(needle):
        return False
    # "I was eighteen." said aloud is an age the speaker was, not their age now
    if '"' in needle:
        return True
    needle = needle.strip(" \"'")
    for paragraph in re.split(r"\n\s*\n|\n", text):
        haystack = normalize_text(paragraph)
        position = haystack.find(needle)
        if position >= 0:
            # an odd number of quotation marks before it opens a speech
            return haystack.count('"', 0, position) % 2 == 1
    return False


def _stated_age(quote: str, fact: str) -> str:
    """'' when the quote states the fact's age; otherwise the rejection code.

    The quote is the evidence and the fact only paraphrases it. A fact the
    model inferred ("young adult (implied by context)") from a quote that
    states no age would become a hard constraint the plan can never satisfy.
    """
    from src.age_constraints import parse_age_text

    stated = parse_age_text(quote)
    if stated is None:
        return "evidence_no_stated_age"
    claimed = parse_age_text(fact)
    if claimed is not None and (claimed[1] < stated[0] or stated[1] < claimed[0]):
        return "evidence_fact_unsupported"
    return ""


def _verify_evidence(item, text: str, names: dict[str, list[str]]) -> tuple[dict | None, str]:
    if not isinstance(item, dict):
        return None, "evidence_malformed"
    subject, kind = item.get("subject"), item.get("kind")
    quote, fact = _clean_quote(item.get("quote")), item.get("fact")
    if not isinstance(subject, str) or kind not in EVIDENCE_KINDS or not isinstance(fact, str) or not fact.strip():
        return None, "evidence_malformed"
    if subject not in names or subject in NARRATOR_IDS:
        return None, "evidence_subject_unknown"
    if quote is None or not quote_in_text(quote, text):
        return None, "evidence_unverified"
    own = _names_in(quote, name_forms(subject, names[subject]))
    # A quote that names somebody else but not the subject is about that other
    # person: attaching it to the subject is exactly the misattribution to refuse.
    others = any(
        _names_in(quote, name_forms(other, other_names) - name_forms(subject, names[subject]))
        for other, other_names in names.items()
        if other != subject
    )
    if not own and (others or not _SUBJECT_PRONOUNS.search(quote)):
        return None, "evidence_unverified"
    if kind == "age":
        code = _stated_age(quote, fact)
        if code:
            return None, code
        if _past_age(quote, text):
            return None, "evidence_past_age"
    return {"subject": subject, "kind": kind, "quote": quote, "fact": fact.strip()[:200]}, ""


def verify_chapter(parsed: dict, text: str, chapter: str, extra_names: dict[str, list[str]] | None = None) -> dict:
    """Verified relations/evidence/mentioned for one analysed chapter window.

    ``extra_names`` are established identities (earlier chapters or a series
    parent) that may be named in a relation without speaking here.
    """
    names = _known_names(parsed, extra_names or {})
    relations: list[dict] = []
    evidence: list[dict] = []
    rejected: list[dict] = []
    for item in parsed.get("relations") if isinstance(parsed.get("relations"), list) else []:
        kept, code = _verify_relation(item, text, names)
        if kept is None:
            rejected.append({"code": code, "item": item})
        else:
            relations.append({**kept, "chapter": chapter})
    for item in parsed.get("evidence") if isinstance(parsed.get("evidence"), list) else []:
        kept, code = _verify_evidence(item, text, names)
        if kept is None:
            rejected.append({"code": code, "item": item})
        else:
            evidence.append({**kept, "chapter": chapter})
    mentioned: dict[str, dict] = {}
    entries = parsed.get("mentioned")
    for char_id, info in (entries.items() if isinstance(entries, dict) else []):
        if isinstance(char_id, str) and _ID.match(char_id) and isinstance(info, dict) and isinstance(info.get("name"), str):
            mentioned[char_id] = {"name": info["name"].strip()[:80]}
    for section in ("relations", "evidence", "mentioned"):
        if section in parsed and not isinstance(parsed[section], (list if section != "mentioned" else dict)):
            rejected.append({"code": f"{section}_not_{'object' if section == 'mentioned' else 'list'}", "item": parsed[section]})
    return {"relations": relations, "evidence": evidence, "mentioned": mentioned, "rejected": rejected}


# ##################################################################
# merge
# all chapter results into one document: edges unioned (≤3 quotes each),
# evidence deduped per id, contradicting parent pairs quarantined.
# Returns the document and the issues to record.
def _item(kind: str, book: str, chapter: str, quote: str, fact: str | None = None) -> dict:
    item = {"kind": kind, "book": book, "chapter": chapter, "quote": quote}
    if fact is not None:
        item["fact"] = fact
    return item


def merge(chapter_results: list[dict], book: str) -> tuple[dict, list[dict]]:
    edges: dict[tuple[str, str, str], dict] = {}
    evidence: dict[str, list[dict]] = {}
    mentioned: dict[str, dict] = {}
    issues: list[dict] = []
    for result in chapter_results:
        if not isinstance(result, dict):
            continue
        for relation in result.get("relations", []):
            key = (relation["a"], relation["rel"], relation["b"])
            edge = edges.setdefault(key, {"a": key[0], "rel": key[1], "b": key[2], "evidence": [], "source": "text"})
            item = _item("relation", book, relation["chapter"], relation["quote"])
            if item not in edge["evidence"] and len(edge["evidence"]) < MAX_QUOTES:
                edge["evidence"].append(item)
        for found in result.get("evidence", []):
            item = _item(found["kind"], book, found["chapter"], found["quote"], found["fact"])
            bucket = evidence.setdefault(found["subject"], [])
            if item not in bucket:
                bucket.append(item)
        for char_id, info in result.get("mentioned", {}).items():
            current = mentioned.setdefault(char_id, dict(info))
            if len(info.get("name", "")) > len(current.get("name", "")):
                current["name"] = info["name"]
        issues.extend(result.get("rejected", []))
    document = {"version": VERSION, "book": book, "edges": list(edges.values()), "mentioned": mentioned, "evidence": evidence}
    issues.extend(_quarantine_contradictions(document))
    return document, issues


_DIRECTED_EXCLUSIVE = ("parent_of", "grandparent_of")


def _quarantine_contradictions(document: dict) -> list[dict]:
    """A parent_of B together with B parent_of A cannot both be true: both go."""
    keys = {(e["a"], e["rel"], e["b"]) for e in document["edges"]}
    bad = {
        key for key in keys
        if key[1] in _DIRECTED_EXCLUSIVE and (key[2], key[1], key[0]) in keys
    }
    if not bad:
        return []
    document["edges"] = [e for e in document["edges"] if (e["a"], e["rel"], e["b"]) not in bad]
    return [{"code": "relation_contradiction", "item": {"a": a, "rel": rel, "b": b}} for a, rel, b in sorted(bad)]


# ##################################################################
# remap
# rewrite every id through the dedup canonical map; ids that are now
# characters leave the mentioned map; edges that collapse onto one person or
# name an id that no longer exists anywhere are dropped and reported
def remap(document: dict, id_to_canonical: dict[str, str], characters: dict) -> tuple[dict, list[dict]]:
    def canon(char_id: str) -> str:
        return id_to_canonical.get(char_id, char_id)

    mentioned: dict[str, dict] = {}
    for char_id, info in document.get("mentioned", {}).items():
        target = canon(char_id)
        if target not in characters:
            mentioned.setdefault(target, dict(info))
    known = set(characters) | set(mentioned)
    issues: list[dict] = []
    edges: dict[tuple[str, str, str], dict] = {}
    for edge in document.get("edges", []):
        a, b, rel = canon(edge["a"]), canon(edge["b"]), edge["rel"]
        if a == b or a not in known or b not in known:
            issues.append({"code": "relation_dropped_after_merge", "item": edge})
            continue
        if rel in SYMMETRIC and b < a:
            a, b = b, a
        merged = edges.setdefault((a, rel, b), {"a": a, "rel": rel, "b": b, "evidence": [], "source": edge.get("source", "text")})
        for item in edge.get("evidence", []):
            if item not in merged["evidence"] and len(merged["evidence"]) < MAX_QUOTES:
                merged["evidence"].append(item)
    evidence: dict[str, list[dict]] = {}
    for char_id, items in document.get("evidence", {}).items():
        target = canon(char_id)
        if target not in known:
            issues.append({"code": "evidence_dropped_after_merge", "item": {"id": char_id}})
            continue
        bucket = evidence.setdefault(target, [])
        bucket.extend(item for item in items if item not in bucket)
    out = {**document, "edges": list(edges.values()), "mentioned": mentioned, "evidence": evidence}
    issues.extend(_quarantine_contradictions(out))
    return out, issues


# ##################################################################
# persistence
def empty(book: str = "") -> dict:
    return {"version": VERSION, "book": book, "edges": [], "mentioned": {}, "evidence": {}}


def write(project: Path, document: dict) -> Path:
    path = project / RELATIONSHIPS_NAME
    path.write_text(json.dumps(document, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def load(project: Path) -> dict:
    """The book's relationships, or an empty document when none were extracted.

    A present but unreadable or wrong-version file fails closed: silently
    planning without relationships would drop the age constraints it carries.
    """
    path = project / RELATIONSHIPS_NAME
    if not path.is_file():
        return empty(project.name)
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or document.get("version") != VERSION or not isinstance(document.get("edges"), list):
        raise ValueError(f"{path} is not a version-{VERSION} relationships document")
    return document


def digest(document: dict) -> str:
    body = {key: document.get(key) for key in ("edges", "mentioned", "evidence")}
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


# ##################################################################
# plan view
# the edges a cast plan carries: both endpoints planned, or one planned and
# the other holding an explicit age (which still bounds the planned one)
def plan_edges(document: dict, planned: set[str]) -> list[dict]:
    aged = {char_id for char_id, items in document.get("evidence", {}).items() if any(i.get("kind") == "age" for i in items)}
    out: list[dict] = []
    for index, edge in enumerate(document.get("edges", [])):
        a, b = edge["a"], edge["b"]
        if (a in planned and b in planned) or (a in planned and b in aged) or (b in planned and a in aged):
            out.append({"a": a, "rel": edge["rel"], "b": b, "evidence_ref": index})
    return out
