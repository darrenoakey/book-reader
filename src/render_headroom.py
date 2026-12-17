"""Per-volume measured render headroom for audiobook synthesis.

Replaces the borrowed flat 300 GiB rollout gate: a render may start on any
healthy volume whose measured free space covers the bytes this book will
actually write, and it stops safely between chapters if space is consumed
by someone else mid-render. Filesystem integrity is a separate gate: a
volume known to be damaged refuses writes regardless of free space.
"""

from __future__ import annotations

import json
import shutil
import tomllib
from dataclasses import dataclass
from pathlib import Path

# 24 kHz 16-bit mono PCM, the format src.audio_synth writes (SAMPLE_RATE).
WAV_BYTES_PER_SECOND = 24_000 * 2
# Spoken English at narration pace; measured Pern renders land at 13-15.
CHARS_PER_SECOND = 14.0
# AAC encode of the finished book plus one temporary encode copy.
M4B_BYTES_PER_SECOND = 8_000
ENCODE_COPIES = 2
RESERVE_FRACTION = 0.15
RESERVE_MIN_BYTES = 1_073_741_824  # 1 GiB floor for filesystem slack


class RenderHeadroomError(RuntimeError):
    """Refuse a render: insufficient measured space or damaged volume."""


@dataclass(frozen=True)
class RenderEstimate:
    speech_seconds: float
    line_wav_bytes: int
    chapter_wav_bytes: int
    encode_bytes: int
    reserve_bytes: int
    required_bytes: int


# ##################################################################
# script text chars
# count only the spoken string values of each {speaker: text} script line
def script_text_chars(script_path: Path) -> int:
    chars = 0
    for raw in script_path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        entry = json.loads(raw)
        if isinstance(entry, dict):
            chars += sum(len(value) for value in entry.values() if isinstance(value, str))
    return chars


# ##################################################################
# estimate render bytes
# line WAVs and the chapter WAVs built from them coexist (lines are kept),
# so peak working bytes hold both, plus encode output and a reserve
def estimate_render_bytes(text_chars: int) -> RenderEstimate:
    seconds = text_chars / CHARS_PER_SECOND
    line_bytes = int(seconds * WAV_BYTES_PER_SECOND)
    chapter_bytes = line_bytes
    encode_bytes = int(seconds * M4B_BYTES_PER_SECOND * ENCODE_COPIES)
    working = line_bytes + chapter_bytes + encode_bytes
    reserve = max(RESERVE_MIN_BYTES, int(working * RESERVE_FRACTION))
    return RenderEstimate(
        speech_seconds=seconds,
        line_wav_bytes=line_bytes,
        chapter_wav_bytes=chapter_bytes,
        encode_bytes=encode_bytes,
        reserve_bytes=reserve,
        required_bytes=working + reserve,
    )


# ##################################################################
# damaged roots
# volumes with verified unresolved damage, from [audiobook] damaged_roots
# in the repo's local config; absent config means no known-damaged roots
def configured_damaged_roots(project: Path) -> tuple[Path, ...]:
    config_path = project.parent.parent / "local" / "config.toml"
    try:
        config = tomllib.loads(config_path.read_text(encoding="utf-8"))
        roots = config.get("audiobook", {}).get("damaged_roots", [])
    except (OSError, tomllib.TOMLDecodeError, AttributeError):
        return ()
    return tuple(Path(root).expanduser() for root in roots if isinstance(root, str))


def _within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except (OSError, ValueError):
        return False
    return True


# ##################################################################
# require render headroom
# fail closed before a render starts, between chapters, and on resume:
# the target volume must not be known-damaged and its live free space
# must cover the measured bytes still to be written
def require_render_headroom(
    project: Path,
    script_paths: list[Path],
    *,
    free_bytes: int | None = None,
    damaged_roots: tuple[Path, ...] | None = None,
) -> RenderEstimate:
    roots = configured_damaged_roots(project) if damaged_roots is None else damaged_roots
    for root in roots:
        if _within(project, root):
            raise RenderHeadroomError(
                f"render volume for {project} is under a filesystem integrity hold "
                f"({root}); refusing to write until the volume verifies healthy"
            )
    estimate = estimate_render_bytes(sum(script_text_chars(path) for path in script_paths))
    free = shutil.disk_usage(project).free if free_bytes is None else free_bytes
    if free < estimate.required_bytes:
        raise RenderHeadroomError(
            f"insufficient render headroom on volume for {project}: {free} bytes free, "
            f"need {estimate.required_bytes} (lines {estimate.line_wav_bytes}, "
            f"chapters {estimate.chapter_wav_bytes}, encode {estimate.encode_bytes}, "
            f"reserve {estimate.reserve_bytes})"
        )
    return estimate
