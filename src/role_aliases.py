"""Possessor-scoped role labels ("her mother" → the person) from relationships.

Built deterministically from verified ``relationships.json`` edges, with no
LLM. A role label only means a person relative to a possessor: "mother" is
nobody, while "menolly's mother" is whoever holds ``parent_of menolly``.
Entries therefore always carry the possessor. Resolution binds only when
exactly one person holds that role for the possessors in scope. Two possible
owners, or no verified edge at all, resolve to None so the caller keeps its
fail-closed behaviour.

Persisted as ``role_aliases.json``:

    {"version": 1, "relations_sha256": "...",
     "entries": [{"label": "mother", "possessor": "menolly", "owner": "mavi", "rel": "parent_of"}]}
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from src.relationships import digest as relations_digest
from src.relationships import name_forms, normalize_text

ROLE_ALIASES_NAME = "role_aliases.json"
VERSION = 1

# relation → owner gender → words the possessor's side uses for the owner
_FORWARD = {
    "parent_of": {"female": ("mother", "mum", "mom", "mam", "mama", "ma"), "male": ("father", "dad", "da", "papa", "pa"), "": ("parent",)},
    "grandparent_of": {
        "female": ("grandmother", "gran", "granny", "grandma"),
        "male": ("grandfather", "grandad", "granda", "grandpa"),
        "": ("grandparent",),
    },
    "aunt_uncle_of": {"female": ("aunt", "auntie"), "male": ("uncle",), "": ()},
    "sibling_of": {"female": ("sister",), "male": ("brother",), "": ("sibling",)},
    "spouse_of": {"female": ("wife",), "male": ("husband",), "": ("spouse",)},
    "mentor_of": {"": ("mentor", "teacher")},
    "fosterer_of": {"female": ("foster-mother", "fostermother"), "male": ("foster-father", "fosterfather"), "": ("fosterer",)},
    "employer_of": {"": ("employer",)},
}
# the inverse direction: words the owner's side uses for the possessor
_INVERSE = {
    "parent_of": {"female": ("daughter",), "male": ("son",), "": ("child",)},
    "grandparent_of": {"female": ("granddaughter",), "male": ("grandson",), "": ("grandchild",)},
    "aunt_uncle_of": {"female": ("niece",), "male": ("nephew",), "": ()},
    "mentor_of": {"": ("apprentice", "pupil", "student")},
    "fosterer_of": {"female": ("foster-daughter",), "male": ("foster-son",), "": ("fosterling",)},
    "employer_of": {"": ("employee",)},
}
_SYMMETRIC = frozenset({"sibling_of", "spouse_of"})
_PRONOUNS = ("her", "his", "my", "their", "your", "our")
_FEMALE = re.compile(r"(?i)\b(?:female|woman|girl|she|her|hers)\b")
_MALE = re.compile(r"(?i)\b(?:male|man|boy|he|his|him)\b")


def _words(table: dict, gender: str) -> tuple[str, ...]:
    if gender in ("female", "male") and gender in table:
        return table[gender]
    return table.get("", ())


# ##################################################################
# gender hint
# a bio states one gender only, or it is unknown; never from a name
def gender_hint(bio: str) -> str:
    female, male = bool(_FEMALE.search(bio or "")), bool(_MALE.search(bio or ""))
    if female != male:
        return "female" if female else "male"
    return "unknown"


def genders_from(characters: dict, plan: dict | None = None) -> dict[str, str]:
    """Plan gender where planned, otherwise a single-gender bio hint."""
    planned = (plan or {}).get("characters", {})
    out: dict[str, str] = {}
    for char_id, info in characters.items():
        entry = planned.get(char_id)
        gender = entry.get("gender") if isinstance(entry, dict) else None
        if gender not in ("male", "female"):
            gender = gender_hint(info.get("bio", "") if isinstance(info, dict) else "")
        out[char_id] = gender
    return out


# ##################################################################
# build
def build(relationships: dict, genders: dict[str, str]) -> dict:
    entries: set[tuple[str, str, str, str]] = set()
    for edge in relationships.get("edges", []):
        a, rel, b = edge["a"], edge["rel"], edge["b"]
        directions = [(a, b, _FORWARD)]
        if rel in _SYMMETRIC:
            directions.append((b, a, _FORWARD))
        elif rel in _INVERSE:
            directions.append((b, a, _INVERSE))
        for owner, possessor, table in directions:
            for label in _words(table.get(rel, {}), genders.get(owner, "unknown")):
                entries.add((label, possessor, owner, rel))
    return {
        "version": VERSION,
        "relations_sha256": relations_digest(relationships),
        "entries": [
            {"label": label, "possessor": possessor, "owner": owner, "rel": rel}
            for label, possessor, owner, rel in sorted(entries)
        ],
    }


def write(project: Path, aliases: dict) -> Path:
    path = project / ROLE_ALIASES_NAME
    path.write_text(json.dumps(aliases, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def load(project: Path) -> dict:
    path = project / ROLE_ALIASES_NAME
    if not path.is_file():
        return {"version": VERSION, "relations_sha256": "", "entries": []}
    aliases = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(aliases, dict) or aliases.get("version") != VERSION or not isinstance(aliases.get("entries"), list):
        raise ValueError(f"{path} is not a version-{VERSION} role alias table")
    return aliases


# ##################################################################
# resolve role label
# the single owner of `label` for `possessor`, or None (no edge, or ambiguous)
def resolve_role_label(aliases: dict, label: str, possessor: str) -> str | None:
    wanted = normalize_text(label)
    owners = {e["owner"] for e in aliases.get("entries", []) if e["label"] == wanted and e["possessor"] == possessor}
    return next(iter(owners)) if len(owners) == 1 else None


_PHRASE = re.compile(r"^(?:the\s+)?(?:(?P<pronoun>" + "|".join(_PRONOUNS) + r")|(?P<name>.+?)'s?)\s+(?P<label>[a-z][a-z-]*)$")


def _id_for_name(name: str, names: dict[str, list[str]]) -> str | None:
    wanted = set(re.findall(r"[\w']+", normalize_text(name)))
    matches = [cid for cid, forms in names.items() if wanted and wanted <= name_forms(cid, forms)]
    return matches[0] if len(matches) == 1 else None


# ##################################################################
# resolve role phrase
# "Menolly's mother" binds through the named possessor, which is globally
# valid. "her mother" / "my father" binds only through the possessors in
# scope (the speaker or point-of-view character, plus anyone named in the
# scene window) and only when exactly one owner results across them.
def resolve_role_phrase(
    aliases: dict,
    phrase: str,
    names: dict[str, list[str]],
    possessor: str | None = None,
    scene_ids: list[str] | None = None,
) -> str | None:
    match = _PHRASE.match(normalize_text(phrase))
    if match is None:
        return None
    label = match.group("label")
    if match.group("name"):
        named = _id_for_name(match.group("name"), names)
        return resolve_role_label(aliases, label, named) if named else None
    candidates = list(dict.fromkeys([p for p in [possessor, *(scene_ids or [])] if p]))
    owners = {owner for p in candidates if (owner := resolve_role_label(aliases, label, p))}
    if len(owners) != 1:
        return None
    owner = next(iter(owners))
    # someone in scope holding the role is not enough when another possessor
    # in scope also has a person under that label we cannot see
    ambiguous = any(
        e["label"] == label and e["possessor"] in candidates and e["owner"] != owner
        for e in aliases.get("entries", [])
    )
    return None if ambiguous else owner


# ##################################################################
# scoped role names
# per-chapter display aliases for speaker narrowing: {owner: ["Menolly's
# Mother", "Her Mother", ...]} for possessors active in the chapter.
# Pronoun forms are offered only for labels that resolve to one owner
# across every active possessor; the named form is always unambiguous.
def scoped_role_names(
    aliases: dict, active_possessors: list[str], names: dict[str, list[str]], genders: dict[str, str] | None = None
) -> dict[str, list[str]]:
    active = set(active_possessors)
    scoped = [e for e in aliases.get("entries", []) if e["possessor"] in active]
    owners_per_label: dict[str, set[str]] = {}
    for entry in scoped:
        owners_per_label.setdefault(entry["label"], set()).add(entry["owner"])
    out: dict[str, list[str]] = {}
    for entry in scoped:
        bucket = out.setdefault(entry["owner"], [])
        label = entry["label"].title()
        display = (names.get(entry["possessor"]) or [entry["possessor"].replace("_", " ")])[0].strip()
        forms = [f"{display}'s {label}"]
        if len(owners_per_label[entry["label"]]) == 1:
            gender = (genders or {}).get(entry["possessor"], "unknown")
            pronouns = {"female": ("Her",), "male": ("His",)}.get(gender, ("Her", "His"))
            forms += [f"{p} {label}" for p in (*pronouns, "My")]
        bucket.extend(form for form in forms if form not in bucket)
    return out
