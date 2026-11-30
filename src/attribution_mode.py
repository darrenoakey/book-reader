"""Pinned per-production attribution mode with a fail-closed eligibility gate.

The engine that attributes a book's dialogue is decided ONCE, when the production is
admitted, and recorded in ``attribution_mode.txt`` beside the production (the same durable
pattern as narrator_voice.txt). A later config flip can never reroute an admitted job:
active renders keep the mode they were admitted with, and resume reads the pinned file.

Modes:
* ``beamer`` — every attribution chunk goes to Beamer (opencode-go/beam-free) via the AgentD3
  chat route. Requires BOTH ``[beamer] enabled = true`` and ``[beamer] eligible = true`` in
  local/config.toml. ``eligible`` is the explicit, fail-closed acknowledgement that the
  book's text leaves this Mac for an external route; unpublished, private or personal
  material must never be attributed by Beamer without it, and there is no silent downgrade —
  an ineligible Beamer request raises instead of falling back to another engine.
* ``scriptor`` — the fine-tuned local Scriptor model ([scriptor] enabled = true).
* ``span-classifier`` — the legacy local qwen span classifier (default).
"""

from __future__ import annotations

import tomllib
from pathlib import Path

from src.beamer_attribution import MODEL as BEAMER_MODEL
from src.scriptor_attribution import CONFIG_PATH, load_scriptor_config

PROJECT_FILE = "attribution_mode.txt"
MODES = ("beamer", "scriptor", "span-classifier")


def _values(path: Path) -> dict:
    if not path.is_file():
        return {}
    with path.open("rb") as stream:
        return tomllib.load(stream)


def beamer_deployment_enabled(path: Path | None = None) -> bool:
    return _values(path or CONFIG_PATH).get("beamer", {}).get("enabled", False) is True


def beamer_deployment_eligible(path: Path | None = None) -> bool:
    """The fail-closed eligibility acknowledgement: external submission is allowed only when
    the deployment explicitly declares it. Default false — private/unpublished material is
    never sent to the external route implicitly."""
    return _values(path or CONFIG_PATH).get("beamer", {}).get("eligible", False) is True


def configured_mode(path: Path | None = None) -> str:
    """The mode a NEW production is admitted with under the current deployment config."""
    path = path or CONFIG_PATH
    if beamer_deployment_enabled(path):
        if not beamer_deployment_eligible(path):
            raise ValueError(
                "[beamer] enabled = true but eligible is not true: refusing to admit a Beamer "
                "production without the explicit external-submission acknowledgement"
            )
        return "beamer"
    if _values(path).get("scriptor", {}).get("enabled", False) is True:
        return "scriptor"
    return "span-classifier"


def resolve_for_admission(path: Path | None = None) -> str:
    """Mode pinned onto a newly admitted production. Fails closed on a Beamer deployment
    without eligibility; never silently substitutes another engine."""
    return configured_mode(path)


def pin(project: Path, mode: str) -> None:
    if mode not in MODES:
        raise ValueError(f"unknown attribution mode {mode!r}")
    (Path(project) / PROJECT_FILE).write_text(mode + "\n", encoding="utf-8")


def pinned(project: Path) -> str | None:
    path = Path(project) / PROJECT_FILE
    if not path.is_file():
        return None
    mode = path.read_text(encoding="utf-8").strip()
    if mode not in MODES:
        raise ValueError(f"{path} holds unknown attribution mode {mode!r}")
    return mode


def mode_for_project(project: Path, path: Path | None = None) -> str:
    """The mode a production must use: the pinned admission decision when present, otherwise
    the current configured mode (a pre-pinning production keeps whatever the deployment says
    today, matching how narrator_voice treats legacy projects)."""
    return pinned(project) or configured_mode(path)


def mode_label(mode: str, path: Path | None = None) -> dict[str, str]:
    if mode == "beamer":
        return {"engine": "beamer", "model": BEAMER_MODEL}
    if mode == "scriptor":
        return {"engine": "scriptor", "model": load_scriptor_config(path or CONFIG_PATH).primary.model}
    return {"engine": "span-classifier"}
