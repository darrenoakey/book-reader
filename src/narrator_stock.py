"""Pinned per-production narrator stock voice with a fail-closed admission gate.

Darren's requirement: a book narrated by a Kokoro stock voice (Kore, ``af_kore``)
must be narrated by it. That choice was never recorded anywhere a render could
honour it. ``[audiobook] narrator_voice`` describes the *designed* narrator
(newsreader and friends); the Kokoro pin lived only in a hand-written
``narrator_stock_voice.txt``, nothing ever wrote that file, and a project
without one silently designed a Breeze clone of the narrator and ran 52% of
its lines through the single Breeze slot. That is how All The Weyrs of Pern was
narrated by Breeze while Dragonsdawn, its own series parent, was narrated by
Kore.

The decision is made ONCE, when the production is admitted, exactly like the
attribution mode: ``[audiobook] narrator_stock_voice`` in local/config.toml
declares the deployment's intent, admission pins it into
``narrator_stock_voice.txt`` beside the production (the file the synthesis
choke point already treats as authoritative), and the voices step fails closed
if the intent is declared but the narrator would route to Breeze. A later config
flip can never reroute an admitted job, and a missing pin can never silently
downgrade the narrator again.

An unset key keeps today's behaviour: an unpinned production narrates on the
configured engine's own narrator, so legacy and deliberately-unpinned
productions are untouched.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

from src.kokoro_voices import ALL_VOICES, NARRATOR_STOCK_FILE
from src.narrator_voice import CONFIG_PATH

CONFIG_SECTION = "audiobook"
CONFIG_KEY = "narrator_stock_voice"
# the file the synthesis choke point (kokoro_voices.narrator_stock_voice) already
# honours; this module is the only writer, so the pin is never hand-made again
PROJECT_FILE = NARRATOR_STOCK_FILE


def _values(path: Path) -> dict:
    if not path.is_file():
        return {}
    with path.open("rb") as stream:
        return tomllib.load(stream)


def configured_stock_voice(path: Path | None = None) -> str | None:
    """The deployment-wide narrator stock voice, or None when none is declared."""
    value = (
        _values(Path(path) if path is not None else CONFIG_PATH)
        .get(CONFIG_SECTION, {})
        .get(CONFIG_KEY)
    )
    if value is None:
        return None
    voice = str(value).strip()
    if voice not in ALL_VOICES:
        raise ValueError(
            f"[audiobook] {CONFIG_KEY} = {voice!r} is not a Kokoro voice in the installed bank"
        )
    return voice


def resolve_for_admission(
    job_override: str | None, path: Path | None = None
) -> str | None:
    """Stock voice pinned onto a newly admitted production.

    An explicit request (``--narrator-stock-voice``) beats the deployment's
    declaration, and is validated rather than silently ignored. Each layer is
    checked against the installed bank so a typo fails at admission, seconds in,
    instead of after a whole render.
    """
    if job_override is not None and str(job_override).strip():
        voice = str(job_override).strip()
        if voice not in ALL_VOICES:
            raise ValueError(
                f"narrator stock voice {voice!r} is not a Kokoro voice in the installed bank"
            )
        return voice
    return configured_stock_voice(path)


def pin(project: Path, voice: str) -> None:
    if voice not in ALL_VOICES:
        raise ValueError(f"unknown narrator stock voice {voice!r}")
    project = Path(project)
    project.mkdir(parents=True, exist_ok=True)
    # a pin is never rewritten onto a different voice: that would change the
    # narrator of an admitted production under a running or resumable render
    existing = pinned(project)
    if existing is not None and existing != voice:
        raise ValueError(
            f"{project.name} is already pinned to narrator stock voice {existing!r}; "
            f"refusing to repin it to {voice!r} (archive the production and explicitly recast)"
        )
    (project / PROJECT_FILE).write_text(voice + "\n", encoding="utf-8")


def pinned(project: Path) -> str | None:
    """The admitted production's stock narrator pin, or None when unpinned."""
    path = Path(project) / PROJECT_FILE
    if not path.is_file():
        return None
    voice = path.read_text(encoding="utf-8").strip()
    if voice not in ALL_VOICES:
        raise ValueError(f"{path} holds unknown narrator stock voice {voice!r}")
    return voice


def require_narrator_route(
    project: Path, engine: str, path: Path | None = None
) -> None:
    """Fail closed when a declared stock narrator would be silently routed to Breeze.

    Called by the voices step BEFORE any reference clip is designed. When the
    deployment declares a stock narrator and the production's narrator would be
    cloned by the speech engine instead, the only honest outcomes are "the pin is
    present" or "stop". This is the exact silent reroute that narrated a whole
    book on Breeze.
    """
    declared = configured_stock_voice(path)
    if declared is None or engine != "breeze":
        return
    if pinned(project) is None:
        raise ValueError(
            f"[audiobook] {CONFIG_KEY} = {declared!r} is declared but {Path(project).name} has no "
            f"{PROJECT_FILE}; the narrator would be silently cloned by Breeze instead of {declared}. "
            f"Admit the production (it pins the file) or write {PROJECT_FILE} explicitly."
        )
