"""Absolute resolution of the external media binaries the pipeline shells out to.

A detached audiobook worker inherits whatever PATH its launching process had,
not the operator's interactive shell PATH: a worker started from a minimal
launchd/agent environment has no Homebrew directory, so a bare ``"ffmpeg"``
raised ``FileNotFoundError`` in the middle of a multi-hour render (Dragonsinger,
after 14 hours of synthesis, at chapter concatenation).

Every media call therefore resolves the binary once through :func:`ffmpeg` /
:func:`ffprobe`: the ambient PATH first (so an operator override still wins),
then the documented per-platform install locations. Resolution is cached per
process and fails closed with one actionable error instead of an ENOENT deep
inside subprocess.
"""

from __future__ import annotations

import functools
import os
import shutil
import subprocess
from pathlib import Path

FFMPEG_NAME = "ffmpeg"
FFPROBE_NAME = "ffprobe"

# Fixed install locations, in preference order. Homebrew (Apple silicon and
# Intel), MacPorts, the Linux package managers, and a static build dropped on
# the PATH-only system directories.
_INSTALL_DIRS = (
    Path("/opt/homebrew/bin"),
    Path("/usr/local/bin"),
    Path("/opt/local/bin"),
    Path("/home/linuxbrew/.linuxbrew/bin"),
    Path("/usr/bin"),
    Path("/bin"),
)
_EXTRA_CANDIDATES = (
    Path.home() / ".local" / "bin",
    Path.home() / "bin",
)


class MediaToolMissing(RuntimeError):
    """A required media binary is not installed where this host can find it."""


# ##################################################################
# resolve one binary
# ambient PATH first (explicit operator intent), then the known install dirs;
# no shell interpolation and no bare name that would ENOENT later.
@functools.cache
def resolve(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    candidates = [directory / name for directory in _INSTALL_DIRS]
    candidates += [directory / name for directory in _EXTRA_CANDIDATES]
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    raise MediaToolMissing(
        f"{name} was not found on PATH ({os.environ.get('PATH', '')}) or in any known install "
        "directory; install it (macOS: `brew install ffmpeg`) or put it on PATH"
    )


def ffmpeg() -> str:
    return resolve(FFMPEG_NAME)


def ffprobe() -> str:
    return resolve(FFPROBE_NAME)


def describe() -> dict[str, str | None]:
    """Non-fatal inventory for diagnostics: which binary would be used, if any."""
    inventory: dict[str, str | None] = {}
    for name in (FFMPEG_NAME, FFPROBE_NAME):
        try:
            inventory[name] = resolve(name)
        except MediaToolMissing:
            inventory[name] = None
    return inventory


# ##################################################################
# interpreter dirs for a spawned child
# a worker re-exec'd by an already-running pipeline must not lose a resolution
# that only this process could make, so the resolved binary's directory is
# prepended for children the pipeline starts itself.
# ##################################################################
# duck mix
# mix a music bed under a voice track, sidechained so the bed dips under speech
# and swells in the gaps. Output length == voice length (amix duration=first),
# so a chapter timeline built from the voice wav stays valid: mixing never
# changes duration. The bed is faded out over its last `fade_out` seconds.
def duck_mix(
    voice: Path,
    bed: Path,
    out: Path,
    *,
    bed_volume: float = 0.35,
    fade_out: float = 2.0,
    sample_rate: int = 24000,
    timeout: float = 300.0,
) -> Path:
    duration = _duration(voice, timeout=timeout)
    fade_start = max(0.0, duration - fade_out)
    # sidechaincompress has a lookahead that trims ~13 ms off the head of the
    # ducked bed; padding the voice key with trailing silence (and using it as
    # the amix "first" input) keeps the mix's end aligned to the narration, and
    # apad+atrim then pins the output to exactly the narration length so the
    # intro timeline is untouched (amix alone returns voice minus the lookahead).
    pad = 0.1
    filter_complex = (
        f"[1:a]volume={bed_volume},afade=t=out:st={fade_start:.3f}:d={fade_out:.3f}[bed];"
        f"[0:a]apad=pad_dur={pad}[voicepad];"
        f"[bed][voicepad]sidechaincompress=threshold=0.02:ratio=8:attack=40:release=800:makeup=1[duck];"
        f"[duck][voicepad]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.95,"
        f"apad,atrim=0:{duration:.3f},asetpts=N/SR/TB"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg(),
        "-y",
        "-i",
        str(voice),
        "-i",
        str(bed),
        "-filter_complex",
        filter_complex,
        "-ar",
        str(sample_rate),
        "-ac",
        "1",
        str(out),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=timeout)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg duck_mix failed: {result.stderr[-400:]}")
    return out


def _duration(path: Path, *, timeout: float = 120.0) -> float:
    cmd = [
        ffprobe(),
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=timeout)
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe duration failed: {result.stderr}")
    return float(result.stdout.strip())


def child_path() -> str:
    path = os.environ.get("PATH", "")
    try:
        directory = str(Path(ffmpeg()).parent)
    except MediaToolMissing:
        return path
    parts = [part for part in path.split(os.pathsep) if part]
    if directory in parts:
        return path
    return os.pathsep.join([directory, *parts])


__all__ = [
    "FFMPEG_NAME",
    "FFPROBE_NAME",
    "MediaToolMissing",
    "child_path",
    "describe",
    "duck_mix",
    "ffmpeg",
    "ffprobe",
    "resolve",
]
