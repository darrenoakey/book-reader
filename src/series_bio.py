"""Series biography: one persistent, provenance-carrying record per character
across every book of a series.

A series is the ``series_parent`` chain recorded by ``series_voices``. The
store (``series_bio.json``) lives at the ROOT production of that chain, so
every sequel appends to the same document. No book writes into another book's
artifacts; only this one file is shared.

The document has this shape:

    {"format": "series-bio-v1",
     "books": [production dir names, in recording order],
     "local_ids": {book: {local_id: canonical_id}},
     "characters": {canonical_id: {"names": [...], "evidence": [item, ...]}}}

Every evidence item carries ``book``, ``chapter``, ``quote`` and ``kind``
provenance (and optionally ``aspect``/``fact``). Items are only ever appended,
never overwritten, so per-book chronology (ages, states, knowledge, voice)
accumulates book by book. A reader resolving the biography for book N sees
only items from the books on N's own parent chain, which means a later book
can never leak into an earlier one.

Identity linking reuses the series identity rules: the same id, or a name
that ``series_voices.resolve_series_identities`` maps to a recorded
character's name/alias, which is the same exact-normalized-name rule that
voice reuse uses. Colliding names fail closed. Names are never guessed fuzzily.
"""

from __future__ import annotations

import fcntl
import json
from contextlib import contextmanager
from pathlib import Path

from src import voice_evidence
from src.series_voices import normalize_name, resolve_series_identities, series_parent

BIO_NAME = "series_bio.json"
BIO_FORMAT = "series-bio-v1"
PROVENANCE = ("book", "chapter", "quote", "kind")


# ##################################################################
# series chain
# root..project production directories following recorded series parents
def series_chain(project: Path) -> list[Path]:
    chain = [Path(project).resolve()]
    while True:
        parent = series_parent(chain[0])
        if parent is None:
            return chain
        parent = parent.resolve()
        if parent in chain:
            raise ValueError(f"series parent chain of {project} loops at {parent}")
        chain.insert(0, parent)


def store_path(project: Path) -> Path:
    return series_chain(project)[0] / BIO_NAME


def _empty() -> dict:
    return {"format": BIO_FORMAT, "books": [], "local_ids": {}, "characters": {}}


def _read(path: Path) -> dict:
    if not path.is_file():
        return _empty()
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("format") != BIO_FORMAT:
        raise ValueError(f"{path} is not a {BIO_FORMAT} document")
    return document


@contextmanager
def _locked(path: Path):
    lock = path.with_name(path.name + ".lock")
    with open(lock, "a+", encoding="utf-8") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _write(path: Path, document: dict) -> None:
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    partial.replace(path)


def load(project: Path) -> dict:
    return _read(store_path(project))


# ##################################################################
# canonical identity
# same id first, then the exact name/alias rule shared with voice reuse
def _canonical(document: dict, book: str, local_id: str, name: str) -> str:
    mapped = document["local_ids"].get(book, {}).get(local_id)
    if mapped:
        return mapped
    if local_id in document["characters"]:
        return local_id
    index = {
        cid: {"name": (entry.get("names") or [cid])[0], "aliases": entry.get("names", [])[1:]}
        for cid, entry in document["characters"].items()
    }
    resolved = resolve_series_identities(index, {local_id: name}) if name else {}
    return resolved.get(local_id, local_id)


def _valid_item(item: object) -> bool:
    return isinstance(item, dict) and all(isinstance(item.get(key), str) and item[key] for key in PROVENANCE)


# ##################################################################
# record evidence
# append provenance items for one character of this book (idempotent:
# identical items are recorded once; nothing is ever replaced)
def record_evidence(project: Path, char_id: str, items: list[dict], names: list[str] | None = None) -> str:
    return record_characters(project, {char_id: {"names": names or [], "evidence": items}})[char_id]


# ##################################################################
# record characters
# {local_id: {"names": [...], "evidence": [...]}} for this book, one locked
# read-modify-write; returns {local_id: canonical_id}
def record_characters(project: Path, entries: dict[str, dict]) -> dict[str, str]:
    project = Path(project).resolve()
    book = project.name
    path = store_path(project)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _locked(path):
        document = _read(path)
        if book not in document["books"]:
            document["books"].append(book)
        mapping = document["local_ids"].setdefault(book, {})
        canonical_ids: dict[str, str] = {}
        for local_id in sorted(entries):
            names = [n for n in entries[local_id].get("names") or [] if isinstance(n, str) and n.strip()]
            canonical = _canonical(document, book, local_id, names[0] if names else "")
            mapping[local_id] = canonical
            canonical_ids[local_id] = canonical
            entry = document["characters"].setdefault(canonical, {"names": [], "evidence": []})
            known = {normalize_name(n) for n in entry["names"]}
            for name in names:
                if normalize_name(name) not in known:
                    entry["names"].append(name)
                    known.add(normalize_name(name))
            stamped = []
            for item in entries[local_id].get("evidence") or []:
                if isinstance(item, dict):
                    item = {**item, "book": item.get("book") or book}
                if not _valid_item(item):
                    raise ValueError(f"series biography evidence for {local_id} lacks {PROVENANCE} provenance: {item!r}")
                stamped.append(item)
            entry["evidence"] = voice_evidence.merge(entry["evidence"], stamped)
        _write(path, document)
    return canonical_ids


# ##################################################################
# record book
# this book's analysed cast (names + verified voice evidence) into the store
def record_book(project: Path, characters: dict) -> dict[str, str]:
    entries = {
        char_id: {"names": [str(info.get("name") or char_id)], "evidence": info.get("voice_evidence") or []}
        for char_id, info in characters.items()
        if isinstance(info, dict) and char_id != "narrator"
    }
    return record_characters(project, entries)


def recorded_books(project: Path) -> list[str]:
    return list(load(project)["books"])


# ##################################################################
# biography for book N
# the merged record as book N may know it: only books on N's own chain.
# char_id is this book's local id; when the book has not been recorded yet
# its display name links it through the same exact name/alias rule.
def biography_for(project: Path, char_id: str, name: str = "") -> dict:
    project = Path(project).resolve()
    chain = [p.name for p in series_chain(project)]
    document = _read(store_path(project))
    canonical = _canonical(document, project.name, char_id, name)
    entry = document["characters"].get(canonical, {"names": [], "evidence": []})
    visible = set(chain)
    return {
        "id": canonical,
        "names": list(entry.get("names", [])),
        "books": chain,
        "evidence": [item for item in entry.get("evidence", []) if item.get("book") in visible],
    }


# ##################################################################
# stated voice
# the speaking-voice evidence that governs this book's casting of char_id:
# this book's own statements when it makes any, else those of the most recent
# earlier book on the chain that made any (a voice may change between books;
# the latest statement up to this book wins, never a later book's)
def stated_voice(project: Path, char_id: str, characters: dict) -> list[dict]:
    if char_id == "narrator":
        return []
    project = Path(project).resolve()
    info = characters.get(char_id) if isinstance(characters.get(char_id), dict) else {}
    own = [{**item, "book": item.get("book") or project.name} for item in info.get("voice_evidence") or [] if isinstance(item, dict)]
    if own:
        return voice_evidence.merge(own)
    if series_parent(project) is None:
        return []
    bio = biography_for(project, char_id, str(info.get("name") or ""))
    voiced = [item for item in bio["evidence"] if item.get("kind") == voice_evidence.KIND]
    for book in reversed(bio["books"]):
        items = [item for item in voiced if item["book"] == book]
        if items:
            return items
    return []


def stated_voice_map(project: Path, characters: dict) -> dict[str, list[dict]]:
    out = {}
    for char_id in sorted(characters):
        items = stated_voice(project, char_id, characters)
        if items:
            out[char_id] = items
    return out


__all__ = [
    "BIO_NAME",
    "biography_for",
    "load",
    "record_book",
    "record_characters",
    "record_evidence",
    "recorded_books",
    "series_chain",
    "stated_voice",
    "stated_voice_map",
    "store_path",
]
