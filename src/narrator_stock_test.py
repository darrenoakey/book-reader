"""Pre-admission guard for the Kokoro stock narrator.

Every test is offline: no engine, no network, no GPU. They pin down the exact
contract that All The Weyrs of Pern slipped through — a deployment that declared
Kore must never have its narrator silently cloned by Breeze.
"""

import json
from pathlib import Path

import pytest

from src import narrator_stock
from src.kokoro_voices import NARRATOR_STOCK_FILE, narrator_stock_voice
from src.narrator_stock import (
    CONFIG_KEY,
    configured_stock_voice,
    pin,
    pinned,
    require_narrator_route,
)


def _config(tmp_path: Path, **audiobook) -> Path:
    path = tmp_path / "config.toml"
    lines = [""]
    if audiobook:
        lines = ["[audiobook]"] + [
            f"{key} = {value!r}" for key, value in audiobook.items()
        ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# ##################################################################
# configured stock voice
# absent key means no declaration; a declared value must be a real bank voice
def test_absent_key_declares_nothing(tmp_path: Path) -> None:
    assert configured_stock_voice(_config(tmp_path)) is None
    assert configured_stock_voice(tmp_path / "missing.toml") is None


def test_declared_voice_is_read_back(tmp_path: Path) -> None:
    assert (
        configured_stock_voice(_config(tmp_path, narrator_stock_voice="af_kore"))
        == "af_kore"
    )


def test_unknown_declared_voice_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not a Kokoro voice"):
        configured_stock_voice(_config(tmp_path, narrator_stock_voice="af_nobody"))


# ##################################################################
# admission resolution
# an explicit request beats the declaration and is validated itself
def test_request_override_beats_declaration_and_is_validated(tmp_path: Path) -> None:
    path = _config(tmp_path, narrator_stock_voice="af_kore")
    assert narrator_stock.resolve_for_admission("am_michael", path) == "am_michael"
    assert narrator_stock.resolve_for_admission(None, path) == "af_kore"
    assert narrator_stock.resolve_for_admission("  ", path) == "af_kore"
    with pytest.raises(ValueError, match="not a Kokoro voice"):
        narrator_stock.resolve_for_admission("not_a_voice", path)


# ##################################################################
# the pin file is the one the synthesis choke point already reads
def test_pin_is_the_file_synthesis_honours(tmp_path: Path) -> None:
    pin(tmp_path, "af_kore")
    assert (tmp_path / NARRATOR_STOCK_FILE).read_text(encoding="utf-8") == "af_kore\n"
    assert pinned(tmp_path) == "af_kore"
    assert (
        narrator_stock_voice(tmp_path) == "af_kore"
    )  # the existing choke point agrees


def test_pin_never_rewrites_a_different_narrator(tmp_path: Path) -> None:
    pin(tmp_path, "af_kore")
    with pytest.raises(ValueError, match="refusing to repin"):
        pin(tmp_path, "am_michael")
    assert pinned(tmp_path) == "af_kore"


def test_pin_rejects_unknown_voice_and_writes_nothing(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown narrator stock voice"):
        pin(tmp_path, "af_nobody")
    assert not (tmp_path / NARRATOR_STOCK_FILE).exists()


def test_pinned_rejects_a_corrupt_file(tmp_path: Path) -> None:
    (tmp_path / NARRATOR_STOCK_FILE).write_text("gibberish\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown narrator stock voice"):
        pinned(tmp_path)


# ##################################################################
# the Weyrs failure, verbatim: declared Kore, no pin, narrator about to be
# cloned by Breeze. Before the guard this returned silently and narrated the
# whole book on the single Breeze slot.
def test_declared_stock_narrator_without_pin_fails_closed_before_breeze_design(
    tmp_path: Path,
) -> None:
    project = tmp_path / "project"
    project.mkdir()
    path = _config(tmp_path, narrator_stock_voice="af_kore")
    with pytest.raises(
        ValueError, match="would be silently cloned by Breeze instead of af_kore"
    ):
        require_narrator_route(project, "breeze", path)
    assert pinned(project) is None  # the gate never fabricates the pin


def test_declared_stock_narrator_with_present_pin_passes(tmp_path: Path) -> None:
    project = tmp_path / "project"
    pin(project, "af_kore")
    path = _config(tmp_path, narrator_stock_voice="af_kore")
    require_narrator_route(project, "breeze", path)  # no raise


def test_undeclared_deployment_keeps_legacy_behaviour(tmp_path: Path) -> None:
    project = tmp_path / "project"
    project.mkdir()
    require_narrator_route(
        project, "breeze", _config(tmp_path)
    )  # no declaration: nothing to enforce
    assert pinned(project) is None


def test_non_breeze_engine_is_not_gated(tmp_path: Path) -> None:
    # a Kokoro production narrates with the mapped stock voice by construction
    project = tmp_path / "project"
    project.mkdir()
    require_narrator_route(
        project, "kokoro", _config(tmp_path, narrator_stock_voice="af_kore")
    )


# ##################################################################
# admission binds the pin beside the narrator choice and attribution mode
def test_bind_production_pins_the_declared_stock_narrator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src import audiobook_request

    config = _config(tmp_path, narrator_stock_voice="af_kore")
    monkeypatch.setattr(audiobook_request, "CONFIG_PATH", config)
    project = tmp_path / "project"
    job = {"narrator_stock_voice": None}
    audiobook_request._record_narrator_stock_voice(project, job, config)
    assert narrator_stock_voice(project) == "af_kore"
    # idempotent: a second admission never changes an admitted production's narrator
    audiobook_request._record_narrator_stock_voice(
        project, {"narrator_stock_voice": "am_michael"}, config
    )
    assert narrator_stock_voice(project) == "af_kore"


def test_bind_production_without_declaration_writes_no_pin(tmp_path: Path) -> None:
    from src import audiobook_request

    project = tmp_path / "project"
    audiobook_request._record_narrator_stock_voice(project, {}, _config(tmp_path))
    assert not (project / NARRATOR_STOCK_FILE).exists()


# ##################################################################
# a pin added after voice preparation is refused by the existing choke point,
# so the guard does not need to re-derive that check
def test_late_pin_without_manifest_entry_is_refused_at_synthesis(
    tmp_path: Path,
) -> None:
    from src.cast_plan import plan_fingerprint, write_plan_sidecar
    from src.voice_assets import SIDECAR_VOICES, require_materialized_voices
    from src.voice_assets_test import DESCRIPTION

    # a plan-bound production (every real project has cast_plan.json); the plan
    # validator returns early for an unbound one, so the fixture must be bound
    project = tmp_path / "project"
    project.mkdir()
    characters = {
        "narrator": {"name": "Narrator", "bio": "An adult American newsreader."}
    }
    profile = {
        "gender": "female",
        "age_band": "adult",
        "accent": "American English",
        "vocal_size": "unknown",
        "approx_age": "40",
        "distinct_from": [],
        "evidence": [],
    }
    plan = {
        "fingerprint": plan_fingerprint(characters, {}),
        "characters": {"narrator": profile},
        "cohorts": [],
    }
    (project / "characters.json").write_text(json.dumps(characters), encoding="utf-8")
    (project / "cast_plan.json").write_text(json.dumps(plan), encoding="utf-8")
    (project / "voices.json").write_text(
        json.dumps({"narrator": {"description": DESCRIPTION}}), encoding="utf-8"
    )
    write_plan_sidecar(project, plan["fingerprint"], SIDECAR_VOICES)
    # the narrator was designed as a Breeze clone (no kokoro_voice entry)
    (project / "breeze_voices.json").write_text(
        json.dumps(
            {
                "narrator": {
                    "ref_wav": "voices/narrator.wav",
                    "ref_text": "x",
                    "description": DESCRIPTION,
                }
            }
        ),
        encoding="utf-8",
    )
    pin(project, "af_kore")
    with pytest.raises(ValueError, match="missing or mismatched Kokoro narrator pin"):
        require_materialized_voices(project, "breeze", {"narrator"})


def test_late_pin_with_matching_manifest_entry_passes(tmp_path: Path) -> None:
    # and the SAME production passes once the manifest narrator entry carries the pin:
    # that manifest rewrite is exactly what the boundary reconcile must perform
    from src.cast_plan import plan_fingerprint, write_plan_sidecar
    from src.voice_assets import SIDECAR_VOICES, require_materialized_voices
    from src.voice_assets_test import DESCRIPTION

    project = tmp_path / "project"
    project.mkdir()
    characters = {
        "narrator": {"name": "Narrator", "bio": "An adult American newsreader."}
    }
    profile = {
        "gender": "female",
        "age_band": "adult",
        "accent": "American English",
        "vocal_size": "unknown",
        "approx_age": "40",
        "distinct_from": [],
        "evidence": [],
    }
    plan = {
        "fingerprint": plan_fingerprint(characters, {}),
        "characters": {"narrator": profile},
        "cohorts": [],
    }
    (project / "characters.json").write_text(json.dumps(characters), encoding="utf-8")
    (project / "cast_plan.json").write_text(json.dumps(plan), encoding="utf-8")
    (project / "voices.json").write_text(
        json.dumps({"narrator": {"description": DESCRIPTION}}), encoding="utf-8"
    )
    write_plan_sidecar(project, plan["fingerprint"], SIDECAR_VOICES)
    (project / "breeze_voices.json").write_text(
        json.dumps(
            {
                "narrator": {
                    "kokoro_voice": "af_kore",
                    "speed": 1.0,
                    "description": DESCRIPTION,
                }
            }
        ),
        encoding="utf-8",
    )
    pin(project, "af_kore")
    require_materialized_voices(project, "breeze", {"narrator"})  # no raise


def test_config_key_name_is_stable() -> None:
    assert CONFIG_KEY == "narrator_stock_voice"
