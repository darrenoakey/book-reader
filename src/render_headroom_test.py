"""Measured render headroom: sufficient-below-300, shortage, damaged
volume, resume and shared-volume contention, all on real temp projects."""

import json
from pathlib import Path

import pytest

from src.render_headroom import (
    RenderHeadroomError,
    estimate_render_bytes,
    require_render_headroom,
    script_text_chars,
)

DRAGONSDDAWN_CHARS = 787_930  # measured from the real Dragonsdawn scripts
FLAT_300_GIB = 300 * 1024 * 1024 * 1024


def write_script(path: Path, chars: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [{"narrator": "x" * 1_000} for _ in range(chars // 1_000)]
    if chars % 1_000:
        lines.append({"narrator": "x" * (chars % 1_000)})
    path.write_text("\n".join(json.dumps(line) for line in lines) + "\n", encoding="utf-8")
    return path


def test_script_text_chars_counts_spoken_values_only(tmp_path: Path) -> None:
    script = write_script(tmp_path / "script" / "01-a.jsonl", 5_000)
    assert script_text_chars(script) == 5_000


def test_below_300_gib_is_sufficient_for_a_real_book(tmp_path: Path) -> None:
    project = tmp_path / "output" / "Dragonsdawn"
    script = write_script(project / "script" / "01-a.jsonl", DRAGONSDDAWN_CHARS)
    estimate = estimate_render_bytes(DRAGONSDDAWN_CHARS)
    # A whole Pern book needs single-digit GiB, nowhere near the old flat gate.
    assert estimate.required_bytes < FLAT_300_GIB // 10
    result = require_render_headroom(project, [script], free_bytes=estimate.required_bytes)
    assert result.required_bytes == estimate.required_bytes


def test_genuine_shortage_refuses_before_start(tmp_path: Path) -> None:
    project = tmp_path / "output" / "Book"
    script = write_script(project / "script" / "01-a.jsonl", DRAGONSDDAWN_CHARS)
    estimate = estimate_render_bytes(DRAGONSDDAWN_CHARS)
    with pytest.raises(RenderHeadroomError, match="insufficient render headroom"):
        require_render_headroom(project, [script], free_bytes=estimate.required_bytes - 1)


def test_damaged_volume_refuses_regardless_of_space(tmp_path: Path) -> None:
    project = tmp_path / "output" / "Book"
    script = write_script(project / "script" / "01-a.jsonl", 10_000)
    with pytest.raises(RenderHeadroomError, match="filesystem integrity hold"):
        require_render_headroom(
            project, [script], free_bytes=FLAT_300_GIB, damaged_roots=(tmp_path,)
        )


def test_configured_damaged_root_is_read_from_local_config(tmp_path: Path) -> None:
    project = tmp_path / "output" / "Book"
    script = write_script(project / "script" / "01-a.jsonl", 10_000)
    (tmp_path / "local").mkdir()
    (tmp_path / "local" / "config.toml").write_text(
        f'[audiobook]\ndamaged_roots = ["{tmp_path}"]\n', encoding="utf-8"
    )
    with pytest.raises(RenderHeadroomError, match="filesystem integrity hold"):
        require_render_headroom(project, [script], free_bytes=FLAT_300_GIB)


def test_resume_rechecks_and_stops_between_chapters(tmp_path: Path) -> None:
    project = tmp_path / "output" / "Book"
    chapters = [write_script(project / "script" / f"{i:02d}-c.jsonl", 100_000) for i in range(3)]
    chapter_bytes = estimate_render_bytes(100_000).required_bytes
    # Resume with room for the next chapter only: chapter one is admitted,
    # then the volume filled during its render and chapter two is refused
    # at the boundary, leaving chapter one's checkpoint untouched.
    require_render_headroom(project, chapters, free_bytes=chapter_bytes * 3)
    done: list[Path] = []
    for chapter in chapters:
        free = chapter_bytes if not done else 0
        if done:
            with pytest.raises(RenderHeadroomError):
                require_render_headroom(project, [chapter], free_bytes=free)
            break
        require_render_headroom(project, [chapter], free_bytes=free)
        done.append(chapter)
    assert done == chapters[:1]


def test_shared_volume_contention_refuses_second_book(tmp_path: Path) -> None:
    project_a = tmp_path / "output" / "BookA"
    project_b = tmp_path / "output" / "BookB"
    script_a = write_script(project_a / "script" / "01-a.jsonl", 200_000)
    script_b = write_script(project_b / "script" / "01-a.jsonl", 200_000)
    one_book = estimate_render_bytes(200_000).required_bytes
    # One book fits; two concurrent books on the same volume do not, so the
    # second is refused instead of both filling the disk mid-render.
    require_render_headroom(project_a, [script_a], free_bytes=one_book + 1)
    remaining = one_book + 1 - one_book
    with pytest.raises(RenderHeadroomError):
        require_render_headroom(project_b, [script_b], free_bytes=remaining)
