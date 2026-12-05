"""Attribution mode pinning and Beamer eligibility gate tests."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from src import attribution_mode
from src.hourly_spans import classify_spans

FIXTURE = (
    '"The tide is turning," said Captain Mara, watching the grey water. '
    '"Then we sail at dawn," replied Old Fenwick, his pipe glowing. '
)
SPEAKERS = ["narrator", "captain_mara", "old_fenwick"]




def _deploy(tmp_path: Path, body: str) -> Path:
    cfg = tmp_path / "config.toml"
    cfg.write_text(body, encoding="utf-8")
    return cfg


def test_admission_pins_beamer_only_with_per_production_eligibility(tmp_path):
    cfg = _deploy(tmp_path, "[beamer]\nenabled = true\n")
    project = tmp_path / "proj"
    project.mkdir()
    mode = attribution_mode.resolve_for_admission(beamer_eligible=True, path=cfg)
    assert mode == "beamer"
    attribution_mode.pin(project, mode)
    assert attribution_mode.pinned(project) == "beamer"


def test_admission_eligible_without_deployment_switch_fails_closed(tmp_path):
    cfg = _deploy(tmp_path, "")
    with pytest.raises(ValueError, match="enabled"):
        attribution_mode.resolve_for_admission(beamer_eligible=True, path=cfg)


def test_admission_without_eligibility_keeps_legacy_even_with_switch_on(tmp_path):
    cfg = _deploy(tmp_path, "[beamer]\nenabled = true\n[scriptor]\nenabled = true\nmodel = \"scriptor:v5\"\n")
    assert attribution_mode.resolve_for_admission(beamer_eligible=False, path=cfg) == "scriptor"
    cfg.write_text("[beamer]\nenabled = true\n", encoding="utf-8")
    assert attribution_mode.resolve_for_admission(beamer_eligible=False, path=cfg) == "span-classifier"


def test_pinned_mode_survives_config_flip(tmp_path):
    project = tmp_path / "proj"
    project.mkdir()
    attribution_mode.pin(project, "beamer")
    cfg = _deploy(tmp_path, "[scriptor]\nenabled = true\nmodel = \"scriptor:v5\"\n")
    # config now says scriptor, but the admitted production keeps beamer
    assert attribution_mode.mode_for_project(project, cfg) == "beamer"


def test_unpinned_legacy_never_gets_beamer(tmp_path):
    project = tmp_path / "proj"
    project.mkdir()
    cfg = _deploy(tmp_path, "[beamer]\nenabled = true\n")
    # the deployment switch alone must NOT reroute an existing unpinned production
    assert attribution_mode.mode_for_project(project, cfg) == "span-classifier"
    cfg.write_text("[beamer]\nenabled = true\n[scriptor]\nenabled = true\nmodel = \"scriptor:v5\"\n", encoding="utf-8")
    assert attribution_mode.mode_for_project(project, cfg) == "scriptor"


def test_mode_label_exact_beamer_identity(tmp_path):
    assert attribution_mode.mode_label("beamer") == {"engine": "beamer", "model": "opencode-go/beam-contributor"}


def test_classify_spans_uses_pinned_project_mode(monkeypatch, tmp_path):
    project = tmp_path / "proj"
    project.mkdir()
    attribution_mode.pin(project, "beamer")
    called = {}

    async def recording_beamer(text, speaker_ids, approved_aliases=None, scoped_references=None, names=None, project_dir=None):
        called["beamer"] = True
        return [{"narrator": text}]

    monkeypatch.setattr("src.hourly_spans.classify_spans_beamer", recording_beamer)
    script = asyncio.run(classify_spans(FIXTURE, SPEAKERS, project_dir=project))
    assert called.get("beamer") is True
    assert script == [{"narrator": FIXTURE}]


def test_classify_spans_explicit_mode_overrides(tmp_path):
    # explicit mode argument beats everything (used by generate_all_scripts' pinned resolution)
    async def recording_llm(text, speaker_ids, approved_aliases=None, scoped_references=None):
        return [{"narrator": text}]

    import src.hourly_spans as hs

    original = hs.classify_spans_llm
    hs.classify_spans_llm = recording_llm
    try:
        script = asyncio.run(classify_spans(FIXTURE, SPEAKERS, mode="span-classifier"))
    finally:
        hs.classify_spans_llm = original
    assert script == [{"narrator": FIXTURE}]
