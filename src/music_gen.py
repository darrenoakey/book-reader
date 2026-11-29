"""Content-addressed arbiter music generation (job type ``music-generate-yue2``).

Minimal arbiter client for generating a sung song or an instrumental bed with
yue2 on the spark GPU box, plus a loudness match helper and the per-book
``music/`` cache. The interface is a thin port of ``~/src/yue2-music``
(``yue2_music.py`` submit/poll/fetch); the job runs on the GPU, so generation
is a blocking, minutes-long operation — callers run it from the (detached)
pipeline, never in an interactive turn.

Cache contract:

* ``music/<song_id>.wav`` — mono 24 kHz wav, duration-bearing, content-keyed by
  the *inputs* (kind/style/lyrics/seed), not by the produced bytes.
* ``music/<song_id>.json`` — sidecar with ``job_id``, ``seed``, ``style``,
  ``lyrics`` (or ``prompt`` for instrumentals), and ``duration`` for audit.
  Written *before* the audio exists nowhere: it is only written once the wav is
  verified, so a sidecar always describes a real cached wav.

Failure contract: any arbiter/reachability/job failure raises
:class:`MusicGenerationError` (a ``RuntimeError``); callers decide whether to
degrade (narrate the lyrics, omit a bed, keep the synthesized chime). Nothing
here fabricates audio.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import subprocess
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

log = logging.getLogger(__name__)

# An ``event`` callback (matching src.llm's routing_events pattern) lets a
# caller observe the poll loop; a test passes one that advances its own clock so
# the real poll/backoff logic runs without a wall-clock wait.
Event = Callable[[str], None]

JOB_TYPE = "music-generate-yue2"
# Direct arbiter server on spark; matches src/arbiter_tts.py (the local proxy
# is not required for submit/poll/result).
DEFAULT_ARBITER_BASE = "http://10.0.0.254:8400"
TERMINAL_STATUSES = {"completed", "failed", "cancelled"}
# yue2 runs ~8 min per candidate on the GB10; the pipeline waits it out.
DEFAULT_TIMEOUT_SECONDS = 4 * 3600
POLL_INTERVAL_SECONDS = 20.0
MIN_WAV_BYTES = 100
SAMPLE_RATE = 24000

MUSIC_DIRNAME = "music"


class MusicGenerationError(RuntimeError):
    """yue2 music generation was requested but could not be produced.

    Raised for arbiter unreachability, job failure, missing/empty audio, or an
    unusable cached artifact. Never contains fabricated audio.
    """


def _arbiter_base() -> str:
    return os.environ.get("ARBITER_BASE", DEFAULT_ARBITER_BASE).rstrip("/")


def _client(timeout: float = 60):
    """Return an ArbiterClient bound to the music arbiter.

    Importing here keeps the dependency lazy and makes the HTTP boundary the
    single seam tests replace — core logic (cache, loudness, detection) never
    touches this function.
    """
    from arbiter_client import ArbiterClient

    return ArbiterClient(base_url=_arbiter_base(), timeout=timeout)


# ##################################################################
# song id
# stable content address of the generation *inputs* so identical inputs always
# map to the same cached file and a style/lyrics/seed change invalidates it.
def song_id(*, style: str, lyrics: str, seed: int, kind: str = "song") -> str:
    material = json.dumps(
        {"kind": kind, "style": style, "lyrics": lyrics, "seed": seed},
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:16]


def cache_dir(output_dir: Path) -> Path:
    return output_dir / MUSIC_DIRNAME


def cache_paths(output_dir: Path, sid: str) -> tuple[Path, Path]:
    directory = cache_dir(output_dir)
    return directory / f"{sid}.wav", directory / f"{sid}.json"


def cache_get(output_dir: Path, sid: str) -> Path | None:
    """Return the cached wav path if a verified wav + sidecar exist, else None."""
    wav_path, sidecar_path = cache_paths(output_dir, sid)
    if wav_path.is_file() and wav_path.stat().st_size >= MIN_WAV_BYTES and sidecar_path.is_file():
        return wav_path
    return None


# ##################################################################
# submit + poll + fetch
# the arbiter HTTP boundary; kept tiny so tests replace it at the client only.
def submit_music(
    *,
    style: str,
    lyrics: str,
    seed: int,
    cot: str = "full",
    fmt: str = "wav",
    why: str = "book-reader song",
    timeout: float = 60,
) -> str:
    client = _client(timeout)
    params = {
        "force": True,
        "style": style,
        "lyrics": lyrics,
        "cot": cot,
        "seed": seed,
        "format": fmt,
    }
    try:
        return client.submit(JOB_TYPE, who="book-reader", why=why, **params)
    except Exception as error:  # ArbiterError / connection errors -> typed
        raise MusicGenerationError(f"submit {JOB_TYPE} failed: {error}") from error


def _poll_until_terminal(client, job_id: str, timeout: float, event: Event | None = None) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            job = client.status(job_id)
        except Exception as error:
            raise MusicGenerationError(f"status poll for {job_id} failed: {error}") from error
        status = job.get("status")
        if status in TERMINAL_STATUSES:
            return job
        if event is not None:
            event("poll")
        else:
            time.sleep(POLL_INTERVAL_SECONDS)
    raise MusicGenerationError(f"music job {job_id} did not finish within {timeout:.0f}s")


def fetch_audio_bytes(job: dict, job_id: str) -> bytes:
    """Pull a completed job's audio, preferring inline base64 then local mount."""
    result = job.get("result") or {}
    data = result.get("data")
    if data:
        return base64.b64decode(data)
    # Fall back to the local-mount resolver via the client for result_path/file.
    try:
        return _client(120).get_result_bytes(job_id)
    except Exception as error:
        raise MusicGenerationError(f"could not fetch audio for job {job_id}: {error}") from error


# ##################################################################
# loudness match
# measure integrated loudness (LUFS) of a wav; returns None if unmeasurable.
def measure_loudness(path: Path, timeout: float = 120.0) -> float | None:
    from src.media_tools import ffmpeg

    cmd = [
        ffmpeg(),
        "-hide_banner",
        "-nostats",
        "-i",
        str(path),
        "-af",
        "loudnorm=print_format=summary",
        "-f",
        "null",
        "-",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=timeout)
    for line in (result.stderr or "").splitlines():
        line = line.strip()
        if line.startswith("Input Integrated:"):
            try:
                return float(line.split(":", 1)[1].strip().split()[0])
            except (ValueError, IndexError):
                return None
    return None


def narration_loudness(output_dir: Path, *, max_chapters: int = 3) -> float | None:
    """Median integrated loudness of the book's narration chapter wavs.

    Used as the loudness target songs are matched to; None when no chapter
    audio is measurable yet (song then keeps its own level).
    """
    audio_dir = output_dir / "audio"
    chapters = sorted(
        p
        for p in audio_dir.glob("*.wav")
        if not p.stem.endswith(".announce") and p.stem not in {"chime", "stinger"}
    )[:max_chapters]
    values = [v for v in (measure_loudness(p) for p in chapters) if v is not None]
    if not values:
        return None
    values.sort()
    return values[len(values) // 2]


def loudness_match(source: Path, target_lufs: float | None, out: Path) -> Path:
    """Resample ``source`` to 24 kHz mono at the narration loudness.

    Uses a measured integrated-loudness gain (deterministic, no pumping) via a
    single ``volume`` pass, not dynamic loudnorm. When ``target_lufs`` is None
    or the source cannot be measured, it only resamples. The output is the
    exact artifact concatenated into a chapter, so it must already be 24 kHz
    mono.
    """
    from src.media_tools import ffmpeg

    out.parent.mkdir(parents=True, exist_ok=True)
    gain = None
    if target_lufs is not None:
        measured = measure_loudness(source)
        if measured is not None:
            gain = target_lufs - measured
    filters = []
    if gain is not None:
        filters.append(f"volume={gain:.2f}dB")
    cmd = [ffmpeg(), "-y", "-i", str(source)]
    if filters:
        cmd += ["-af", ",".join(filters)]
    cmd += ["-ar", str(SAMPLE_RATE), "-ac", "1", str(out)]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise MusicGenerationError(f"loudness match failed: {result.stderr[-400:]}")
    return out


# ##################################################################
# generate into cache
# submit -> poll -> fetch -> loudness match -> write wav + sidecar atomically.
def generate(
    output_dir: Path,
    *,
    sid: str,
    style: str,
    lyrics: str,
    seed: int,
    kind: str = "song",
    title: str = "",
    target_lufs: float | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    event: Event | None = None,
) -> Path:
    """Generate (or return the cached) music wav for ``sid``.

    On any failure raises :class:`MusicGenerationError`; nothing is written to
    the cache on failure.
    """
    cached = cache_get(output_dir, sid)
    if cached is not None:
        return cached
    if not isinstance(lyrics, str) or not lyrics.strip():
        raise MusicGenerationError("YuE2 requires non-empty lyrics; provide authored instrumental assets instead")
    client = _client(60)
    params = {
        "force": True,
        "style": style,
        "lyrics": lyrics,
        "cot": "full",
        "seed": seed,
        "format": "wav",
    }
    try:
        job_id = client.submit(JOB_TYPE, who="book-reader", why=f"{kind}: {title or sid}", **params)
    except Exception as error:
        raise MusicGenerationError(f"submit {JOB_TYPE} failed: {error}") from error
    job = _poll_until_terminal(client, job_id, timeout, event)
    if job.get("status") != "completed":
        raise MusicGenerationError(f"music job {job_id} {job.get('status')}: {job.get('error')}")
    raw = fetch_audio_bytes(job, job_id)
    if len(raw) < MIN_WAV_BYTES:
        raise MusicGenerationError(f"music job {job_id} returned no usable audio")

    directory = cache_dir(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    wav_path, sidecar_path = cache_paths(output_dir, sid)
    # loudness-match + resample the fetched audio into the canonical cache wav.
    fd, tmp_raw = tempfile.mkstemp(dir=directory, prefix=sid + ".", suffix=".raw")
    fd_out, tmp_wav = tempfile.mkstemp(dir=directory, prefix=sid + ".", suffix=".tmp.wav")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        os.close(fd_out)
        loudness_match(Path(tmp_raw), target_lufs, Path(tmp_wav))
        os.replace(tmp_wav, wav_path)
    finally:
        Path(tmp_raw).unlink(missing_ok=True)
        Path(tmp_wav).unlink(missing_ok=True)

    sidecar = {
        "song_id": sid,
        "kind": kind,
        "title": title,
        "style": style,
        "lyrics": lyrics,
        "seed": seed,
        "job_id": job_id,
        "job_status": job.get("status"),
        "duration": job.get("result", {}).get("duration"),
        "truncated": job.get("result", {}).get("truncated"),
    }
    fd, tmp_json = tempfile.mkstemp(dir=directory, prefix=sid + ".", suffix=".tmp.json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(sidecar, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_json, sidecar_path)
    finally:
        Path(tmp_json).unlink(missing_ok=True)
    return wav_path


def get_or_generate(
    output_dir: Path,
    *,
    style: str,
    lyrics: str,
    seed: int = 42001,
    kind: str = "song",
    title: str = "",
    target_lufs: float | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> Path:
    """Convenience: compute the content id, then return cached-or-generated wav."""
    sid = song_id(style=style, lyrics=lyrics, seed=seed, kind=kind)
    return generate(
        output_dir,
        sid=sid,
        style=style,
        lyrics=lyrics,
        seed=seed,
        kind=kind,
        title=title,
        target_lufs=target_lufs,
        timeout=timeout,
    )
