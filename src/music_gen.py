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
import math
import os
import subprocess
import tempfile
import time
import wave
from collections.abc import Callable
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

# An ``event`` callback (matching src.llm's routing_events pattern) lets a
# caller observe the poll loop; a test passes one that advances its own clock so
# the real poll/backoff logic runs without a wall-clock wait.
Event = Callable[[str], None]

JOB_TYPE = "music-generate-yue2"
DEMUCS_JOB_TYPE = "demucs"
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
DERIVED_DIRNAME = "derived"
DERIVED_MUSIC_VERSION = 1
MAX_INSTRUMENTAL_SECONDS = 10.0
VOCAL_FRAME_SEC = 0.05
MIN_VOCAL_SPAN_SEC = 0.20
MERGE_VOCAL_GAP_SEC = 0.75
VOCAL_PAD_BEFORE_SEC = 0.35
VOCAL_PAD_AFTER_SEC = 0.45
INTERLUDE_CROSSFADE_SEC = 0.35
INTRO_FADE_IN_MAX_SEC = 1.0
OUTRO_FADE_OUT_MAX_SEC = 1.5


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


# ##################################################################
# sha256 file
# hash audio bytes in chunks for versioned derived-cache binding
def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


# ##################################################################
# derived cache identity
# content-addressed key bound to raw audio hash, cap policy, and derived version
def derived_key(
    *,
    source_sha256: str,
    max_instrumental_seconds: float = MAX_INSTRUMENTAL_SECONDS,
    has_lyrics: bool = True,
    version: int = DERIVED_MUSIC_VERSION,
) -> str:
    material = json.dumps(
        {
            "version": int(version),
            "source_sha256": source_sha256,
            "max_instrumental_seconds": round(float(max_instrumental_seconds), 4),
            "has_lyrics": bool(has_lyrics),
        },
        sort_keys=True,
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:16]


def derived_cache_dir(output_dir: Path, *, version: int = DERIVED_MUSIC_VERSION) -> Path:
    return cache_dir(output_dir) / DERIVED_DIRNAME / f"v{int(version)}"


def derived_cache_paths(
    output_dir: Path, key: str, *, version: int = DERIVED_MUSIC_VERSION
) -> tuple[Path, Path]:
    directory = derived_cache_dir(output_dir, version=version)
    return directory / f"{key}.wav", directory / f"{key}.json"


def derived_cache_get(
    output_dir: Path,
    key: str,
    *,
    source_sha256: str,
    max_instrumental_seconds: float = MAX_INSTRUMENTAL_SECONDS,
    has_lyrics: bool = True,
    version: int = DERIVED_MUSIC_VERSION,
) -> Path | None:
    wav_path, sidecar_path = derived_cache_paths(output_dir, key, version=version)
    if not (wav_path.is_file() and wav_path.stat().st_size >= MIN_WAV_BYTES and sidecar_path.is_file()):
        return None
    try:
        meta = json.loads(sidecar_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(meta, dict):
        return None
    if (
        meta.get("version") != int(version)
        or meta.get("derived_key") != key
        or meta.get("source_sha256") != source_sha256
        or meta.get("max_instrumental_seconds") != round(float(max_instrumental_seconds), 4)
        or meta.get("has_lyrics") != bool(has_lyrics)
        or meta.get("derived_sha256") != _sha256_file(wav_path)
    ):
        return None
    return wav_path


# ##################################################################
# read mono float pcm
# decode wav to mono float32 in [-1, 1]; fast stdlib path for PCM16
def _read_mono_float(path: Path, *, target_rate: int | None = None) -> tuple[np.ndarray, int]:
    try:
        with wave.open(str(path), "rb") as handle:
            sr = handle.getframerate()
            nch = handle.getnchannels()
            sw = handle.getsampwidth()
            nframes = handle.getnframes()
            if sw == 2 and (target_rate is None or sr == target_rate):
                raw = handle.readframes(nframes)
                arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                if nch > 1:
                    arr = arr.reshape(-1, nch).mean(axis=1)
                return arr, sr
    except (wave.Error, OSError):
        pass
    from src.media_tools import ffmpeg

    out_rate = target_rate or SAMPLE_RATE
    cmd = [
        ffmpeg(),
        "-v",
        "error",
        "-i",
        str(path),
        "-ar",
        str(out_rate),
        "-ac",
        "1",
        "-f",
        "s16le",
        "pipe:1",
    ]
    result = subprocess.run(cmd, capture_output=True, check=False)
    if result.returncode != 0 or not result.stdout:
        raise MusicGenerationError(f"could not decode audio {path}: {result.stderr.decode(errors='replace')[-300:]}")
    arr = np.frombuffer(result.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    return arr, out_rate


def _write_mono_wav_atomic(samples: np.ndarray, sample_rate: int, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = np.round(clipped * 32767.0).astype("<i2")
    fd, tmp_name = tempfile.mkstemp(dir=out_path.parent, prefix=out_path.stem + ".", suffix=".tmp.wav")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with wave.open(str(tmp_path), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(sample_rate)
            handle.writeframes(pcm.tobytes())
        with tmp_path.open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(tmp_path, out_path)
    finally:
        tmp_path.unlink(missing_ok=True)
    return out_path


# ##################################################################
# separate vocal stem
# submit demucs separation through the arbiter HTTP boundary to isolate singing
def separate_vocal_stem(
    source_wav: Path,
    *,
    title: str = "",
    sid: str = "",
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    event: Event | None = None,
) -> tuple[bytes, str]:
    client = _client(120)
    encoded = base64.b64encode(source_wav.read_bytes()).decode("ascii")
    try:
        job_id = client.submit(
            DEMUCS_JOB_TYPE,
            who="book-reader",
            why=f"vocal stem: {title or sid or source_wav.stem}",
            audio=encoded,
            return_b64=True,
        )
    except Exception as error:
        raise MusicGenerationError(f"submit {DEMUCS_JOB_TYPE} failed: {error}") from error
    job = _poll_until_terminal(client, job_id, timeout, event)
    if job.get("status") != "completed":
        raise MusicGenerationError(f"demucs job {job_id} {job.get('status')}: {job.get('error')}")
    result = job.get("result") or {}
    vocals_b64 = result.get("vocals_b64") or result.get("data")
    if vocals_b64:
        raw = base64.b64decode(vocals_b64)
    else:
        try:
            raw = _client(120).get_result_bytes(job_id)
        except Exception as error:
            raise MusicGenerationError(f"could not fetch vocals stem for job {job_id}: {error}") from error
    if len(raw) < MIN_WAV_BYTES:
        raise MusicGenerationError(f"demucs job {job_id} returned no usable vocal stem")
    return raw, job_id


TRANSCRIBE_JOB_TYPE = "transcribe"
TRANSCRIBE_WORD_PAD_SEC = 0.35


# ##################################################################
# detect vocal spans via transcribe
# fallback vocal timing via Arbiter whisper-large word/segment timestamps when
# demucs stem separation is unavailable (e.g. worker CUDA/NVML failure).
# Never fabricates spans: returns [] if no timed words/segments are found.
def detect_vocal_spans_via_transcribe(
    source_wav: Path,
    duration: float,
    *,
    title: str = "",
    sid: str = "",
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    event: Event | None = None,
) -> tuple[list[tuple[float, float]], str]:
    client = _client(120)
    encoded = base64.b64encode(source_wav.read_bytes()).decode("ascii")
    try:
        job_id = client.submit(
            TRANSCRIBE_JOB_TYPE,
            who="book-reader",
            why=f"vocal timing fallback: {title or sid or source_wav.stem}",
            audio=encoded,
            language="en",
        )
    except Exception as error:
        raise MusicGenerationError(f"submit {TRANSCRIBE_JOB_TYPE} failed: {error}") from error
    job = _poll_until_terminal(client, job_id, timeout, event)
    if job.get("status") != "completed":
        raise MusicGenerationError(f"transcribe job {job_id} {job.get('status')}: {job.get('error')}")
    result = job.get("result") or {}
    payload_raw = result.get("data")
    if isinstance(payload_raw, str):
        try:
            payload = json.loads(base64.b64decode(payload_raw).decode("utf-8"))
        except Exception as error:
            raise MusicGenerationError(f"transcribe job {job_id} returned unreadable JSON: {error}") from error
    elif isinstance(payload_raw, dict):
        payload = payload_raw
    else:
        payload = result
    segments = payload.get("segments") if isinstance(payload, dict) else None
    if not isinstance(segments, list):
        return [], job_id
    raw_spans: list[tuple[float, float]] = []
    for seg in segments:
        if not isinstance(seg, dict):
            continue
        words = seg.get("words")
        if isinstance(words, list) and words:
            starts = [float(w["start"]) for w in words if isinstance(w, dict) and w.get("start") is not None]
            ends = [float(w["end"]) for w in words if isinstance(w, dict) and w.get("end") is not None]
            if starts and ends:
                s = max(0.0, min(starts) - TRANSCRIBE_WORD_PAD_SEC)
                e = min(duration, max(ends) + TRANSCRIBE_WORD_PAD_SEC)
                if e > s:
                    raw_spans.append((s, e))
                continue
        if seg.get("start") is not None and seg.get("end") is not None:
            s = max(0.0, float(seg["start"]) - TRANSCRIBE_WORD_PAD_SEC)
            e = min(duration, float(seg["end"]) + TRANSCRIBE_WORD_PAD_SEC)
            if e > s:
                raw_spans.append((s, e))
    if not raw_spans:
        return [], job_id
    raw_spans.sort()
    merged: list[tuple[float, float]] = [raw_spans[0]]
    for s, e in raw_spans[1:]:
        ps, pe = merged[-1]
        if s - pe <= MERGE_VOCAL_GAP_SEC:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return [(round(s, 4), round(e, 4)) for s, e in merged], job_id


# ##################################################################
# frame dbfs
# compute per-frame RMS level in dBFS over fixed-duration windows
def _frame_db(samples: np.ndarray, sample_rate: int, frame_sec: float = VOCAL_FRAME_SEC) -> np.ndarray:
    step = max(1, round(sample_rate * frame_sec))
    n_frames = len(samples) // step
    if n_frames == 0:
        if len(samples) == 0:
            return np.empty(0, dtype=np.float32)
        rms = float(np.sqrt(np.mean(samples * samples) + 1e-12))
        return np.array([20.0 * math.log10(rms)], dtype=np.float32)
    trimmed = samples[: n_frames * step].reshape(n_frames, step)
    rms = np.sqrt(np.mean(trimmed * trimmed, axis=1) + 1e-12)
    return (20.0 * np.log10(rms)).astype(np.float32)


# ##################################################################
# detect vocal spans
# identify active singing intervals from an isolated vocal stem (and optional mix)
def detect_vocal_spans(
    vocals_wav: Path,
    mix_wav: Path | None = None,
    *,
    frame_sec: float = VOCAL_FRAME_SEC,
) -> list[tuple[float, float]]:
    v_samples, v_sr = _read_mono_float(vocals_wav)
    if len(v_samples) == 0:
        return []
    duration = len(v_samples) / float(v_sr)
    v_db = _frame_db(v_samples, v_sr, frame_sec)
    if len(v_db) == 0 or float(np.max(v_db)) < -48.0:
        return []

    m_db: np.ndarray | None = None
    if mix_wav is not None:
        m_samples, m_sr = _read_mono_float(mix_wav)
        m_raw = _frame_db(m_samples, m_sr, frame_sec)
        if len(m_raw) > 0:
            n = min(len(v_db), len(m_raw))
            v_db = v_db[:n]
            m_db = m_raw[:n]

    audible = v_db[v_db > -55.0]
    if len(audible) == 0:
        return []
    active_ref = float(np.percentile(audible, 95))
    hi_db = max(active_ref - 20.0, -40.0)
    lo_db = max(active_ref - 26.0, -46.0)

    if m_db is not None:
        diff = v_db - m_db
        seeds = (v_db >= hi_db) & (diff >= -16.0)
        sustain = (v_db >= lo_db) & (diff >= -20.0)
    else:
        seeds = v_db >= hi_db
        sustain = v_db >= lo_db

    # Hysteresis: retain contiguous sustain runs containing at least one strong seed.
    raw_spans: list[tuple[float, float]] = []
    idx = 0
    total = len(sustain)
    while idx < total:
        if not sustain[idx]:
            idx += 1
            continue
        start_idx = idx
        has_seed = False
        while idx < total and sustain[idx]:
            if seeds[idx]:
                has_seed = True
            idx += 1
        if has_seed:
            start_s = start_idx * frame_sec
            end_s = min(duration, idx * frame_sec)
            if end_s - start_s >= MIN_VOCAL_SPAN_SEC:
                raw_spans.append((start_s, end_s))

    if not raw_spans:
        return []
    merged: list[tuple[float, float]] = [raw_spans[0]]
    for start_s, end_s in raw_spans[1:]:
        prev_start, prev_end = merged[-1]
        if start_s - prev_end <= MERGE_VOCAL_GAP_SEC:
            merged[-1] = (prev_start, max(prev_end, end_s))
        else:
            merged.append((start_s, end_s))
    return [(round(s, 4), round(e, 4)) for s, e in merged]


# ##################################################################
# water-filling allocation
# cap instrumental spans evenly to budget while respecting per-span safety floors
def _waterfill_durations(durations: list[float], floors: list[float], budget: float) -> list[float]:
    total = sum(durations)
    if total <= budget + 1e-9:
        return list(durations)
    floor_total = sum(floors)
    if floor_total >= budget - 1e-9:
        return list(floors)
    lo = 0.0
    hi = max(durations)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        allocated = sum(min(max(mid, fl), dur) for dur, fl in zip(durations, floors))
        if allocated < budget:
            lo = mid
        else:
            hi = mid
    level = 0.5 * (lo + hi)
    return [min(max(level, fl), dur) for dur, fl in zip(durations, floors)]


def _merge_spans(spans: list[tuple[float, float]], duration: float) -> list[tuple[float, float]]:
    cleaned = sorted(
        (max(0.0, min(duration, float(s))), max(0.0, min(duration, float(e))))
        for s, e in spans
        if float(e) > float(s)
    )
    if not cleaned:
        return []
    merged = [cleaned[0]]
    for s, e in cleaned[1:]:
        ps, pe = merged[-1]
        if s <= pe + 1e-6:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


# ##################################################################
# plan instrumental trim
# cap combined instrumental-only sections to max_instrumental_seconds while
# keeping every vocal span intact with protective onset/tail cushions
def plan_instrumental_trim(
    duration: float,
    vocal_spans: list[tuple[float, float]],
    *,
    max_instrumental_seconds: float = MAX_INSTRUMENTAL_SECONDS,
    preserve_missing_vocals: bool = True,
) -> dict:
    duration = max(0.0, float(duration))
    cap = max(0.0, float(max_instrumental_seconds))
    vocals = _merge_spans(vocal_spans, duration)

    if not vocals:
        if preserve_missing_vocals or duration <= cap + 1e-6:
            reason = "no_vocals_detected_preserved" if preserve_missing_vocals else "within_instrumental_cap"
            return {
                "trimmed": False,
                "reason": reason,
                "original_duration": round(duration, 4),
                "target_duration": round(duration, 4),
                "original_instrumental_seconds": round(duration, 4),
                "kept_instrumental_seconds": round(duration, 4),
                "vocal_spans": [],
                "pieces": [{"start": 0.0, "end": round(duration, 4), "crossfade_in": 0.0}],
                "fade_in_sec": 0.0,
                "fade_out_sec": 0.0,
            }
        fade_out = min(OUTRO_FADE_OUT_MAX_SEC, cap * 0.5)
        return {
            "trimmed": True,
            "reason": "pure_instrumental_capped",
            "original_duration": round(duration, 4),
            "target_duration": round(cap, 4),
            "original_instrumental_seconds": round(duration, 4),
            "kept_instrumental_seconds": round(cap, 4),
            "vocal_spans": [],
            "pieces": [{"start": 0.0, "end": round(cap, 4), "crossfade_in": 0.0}],
            "fade_in_sec": 0.0,
            "fade_out_sec": round(fade_out, 4),
        }

    inst_spans: list[tuple[float, float, str, float]] = []
    if vocals[0][0] > 1e-4:
        dur = vocals[0][0]
        inst_spans.append((0.0, vocals[0][0], "intro", min(dur, VOCAL_PAD_BEFORE_SEC)))
    for i in range(len(vocals) - 1):
        a, b = vocals[i][1], vocals[i + 1][0]
        if b - a > 1e-4:
            dur = b - a
            inst_spans.append((a, b, "interlude", min(dur, VOCAL_PAD_BEFORE_SEC + VOCAL_PAD_AFTER_SEC)))
    if duration - vocals[-1][1] > 1e-4:
        a = vocals[-1][1]
        dur = duration - a
        inst_spans.append((a, duration, "outro", min(dur, VOCAL_PAD_AFTER_SEC)))

    orig_inst = sum(b - a for a, b, _, _ in inst_spans)
    vocal_total = sum(e - s for s, e in vocals)
    if orig_inst <= cap + 1e-6:
        return {
            "trimmed": False,
            "reason": "within_instrumental_cap",
            "original_duration": round(duration, 4),
            "target_duration": round(duration, 4),
            "original_instrumental_seconds": round(orig_inst, 4),
            "kept_instrumental_seconds": round(orig_inst, 4),
            "vocal_spans": [[round(s, 4), round(e, 4)] for s, e in vocals],
            "pieces": [{"start": 0.0, "end": round(duration, 4), "crossfade_in": 0.0}],
            "fade_in_sec": 0.0,
            "fade_out_sec": 0.0,
        }

    durations = [b - a for a, b, _, _ in inst_spans]
    floors = [fl for _, _, _, fl in inst_spans]
    kept_list = _waterfill_durations(durations, floors, cap)

    # Assemble chronological kept regions and collapse touching regions so no cut touches vocal boundaries.
    raw_regions: list[tuple[float, float, float]] = []  # (start, end, crossfade_in)
    fade_in_sec = 0.0
    fade_out_sec = 0.0
    any_cut = False
    kept_inst_total = 0.0

    inst_by_start = {a: (a, b, role, kept) for (a, b, role, _), kept in zip(inst_spans, kept_list)}
    # Walk intro, then each (vocal_i, interlude_i), then outro.
    if 0.0 in inst_by_start:
        a, b, _role, kept = inst_by_start[0.0]
        if kept < (b - a) - 0.05:
            any_cut = True
            start_pos = max(a, b - kept)
            fade_in_sec = min(INTRO_FADE_IN_MAX_SEC, kept * 0.4)
            raw_regions.append((start_pos, b, 0.0))
            kept_inst_total += b - start_pos
        else:
            raw_regions.append((a, b, 0.0))
            kept_inst_total += b - a

    for i, (vs, ve) in enumerate(vocals):
        raw_regions.append((vs, ve, 0.0))
        if i < len(vocals) - 1 and ve in inst_by_start:
            a, b, _role, kept = inst_by_start[ve]
            span_dur = b - a
            if kept < span_dur - 0.05:
                any_cut = True
                xfade = min(INTERLUDE_CROSSFADE_SEC, kept * 0.25)
                head_len = min(span_dur * 0.5, max(VOCAL_PAD_AFTER_SEC, (kept + xfade) * 0.5))
                tail_len = min(span_dur * 0.5, max(VOCAL_PAD_BEFORE_SEC, (kept + xfade) - head_len))
                if a + head_len >= b - tail_len - 1e-4:
                    raw_regions.append((a, b, 0.0))
                    kept_inst_total += span_dur
                else:
                    raw_regions.append((a, a + head_len, 0.0))
                    raw_regions.append((b - tail_len, b, xfade))
                    kept_inst_total += head_len + tail_len - xfade
            else:
                raw_regions.append((a, b, 0.0))
                kept_inst_total += span_dur

    last_end = vocals[-1][1]
    if last_end in inst_by_start:
        a, b, _role, kept = inst_by_start[last_end]
        if kept < (b - a) - 0.05:
            any_cut = True
            end_pos = min(b, a + kept)
            fade_out_sec = min(OUTRO_FADE_OUT_MAX_SEC, kept * 0.5)
            raw_regions.append((a, end_pos, 0.0))
            kept_inst_total += end_pos - a
        else:
            raw_regions.append((a, b, 0.0))
            kept_inst_total += b - a

    pieces: list[dict] = []
    for s, e, xfade in raw_regions:
        if e <= s + 1e-6:
            continue
        if pieces and xfade == 0.0 and abs(s - pieces[-1]["end"]) <= 1e-3:
            pieces[-1]["end"] = e
        else:
            pieces.append({"start": s, "end": e, "crossfade_in": xfade})

    target_duration = sum(p["end"] - p["start"] - p["crossfade_in"] for p in pieces)
    return {
        "trimmed": any_cut,
        "reason": "instrumental_capped" if any_cut else "within_instrumental_cap",
        "original_duration": round(duration, 4),
        "target_duration": round(target_duration, 4),
        "original_instrumental_seconds": round(orig_inst, 4),
        "kept_instrumental_seconds": round(kept_inst_total, 4),
        "vocal_seconds": round(vocal_total, 4),
        "vocal_spans": [[round(s, 4), round(e, 4)] for s, e in vocals],
        "pieces": [
            {
                "start": round(p["start"], 4),
                "end": round(p["end"], 4),
                "crossfade_in": round(p["crossfade_in"], 4),
            }
            for p in pieces
        ],
        "fade_in_sec": round(fade_in_sec, 4),
        "fade_out_sec": round(fade_out_sec, 4),
    }


# ##################################################################
# render trimmed wav
# sample-accurate slicing with cosine fades and Hann crossfades on mono 24 kHz PCM
def render_trimmed_wav(source_wav: Path, plan: dict, out_wav: Path) -> Path:
    samples, sr = _read_mono_float(source_wav, target_rate=SAMPLE_RATE)
    if not plan.get("trimmed"):
        return _write_mono_wav_atomic(samples, sr, out_wav)
    pieces = plan.get("pieces") or []
    if not pieces:
        raise MusicGenerationError(f"trim plan for {source_wav.name} has no audio pieces")

    assembled: np.ndarray | None = None
    total_samples = len(samples)
    for piece in pieces:
        start_i = max(0, min(total_samples, round(float(piece["start"]) * sr)))
        end_i = max(start_i, min(total_samples, round(float(piece["end"]) * sr)))
        chunk = samples[start_i:end_i].copy()
        if len(chunk) == 0:
            continue
        if assembled is None:
            assembled = chunk
            continue
        xfade_n = round(float(piece.get("crossfade_in", 0.0)) * sr)
        xfade_n = min(xfade_n, len(assembled) // 2, len(chunk) // 2)
        if xfade_n > 1:
            ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, xfade_n, dtype=np.float32)))
            blended = assembled[-xfade_n:] * (1.0 - ramp) + chunk[:xfade_n] * ramp
            assembled = np.concatenate([assembled[:-xfade_n], blended, chunk[xfade_n:]])
        else:
            assembled = np.concatenate([assembled, chunk])

    if assembled is None or len(assembled) == 0:
        raise MusicGenerationError(f"trim plan for {source_wav.name} produced empty audio")

    fade_in_n = min(round(float(plan.get("fade_in_sec", 0.0)) * sr), len(assembled) // 2)
    if fade_in_n > 1:
        ramp_in = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, fade_in_n, dtype=np.float32)))
        assembled[:fade_in_n] *= ramp_in

    fade_out_n = min(round(float(plan.get("fade_out_sec", 0.0)) * sr), len(assembled) // 2)
    if fade_out_n > 1:
        ramp_out = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, fade_out_n, dtype=np.float32)))
        assembled[-fade_out_n:] *= ramp_out

    return _write_mono_wav_atomic(assembled, sr, out_wav)


# ##################################################################
# derive playback wav
# produce and cache a versioned audiobook playback song with combined
# instrumental-only time capped to ~10 s while preserving all lyrics
def derive_playback_wav(
    output_dir: Path,
    source_wav: Path,
    *,
    sid: str,
    lyrics: str = "",
    title: str = "",
    max_instrumental_seconds: float = MAX_INSTRUMENTAL_SECONDS,
    vocal_spans: list[tuple[float, float]] | None = None,
    version: int = DERIVED_MUSIC_VERSION,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    event: Event | None = None,
) -> Path:
    if not source_wav.is_file() or source_wav.stat().st_size < MIN_WAV_BYTES:
        raise MusicGenerationError(f"source song wav missing or empty: {source_wav}")
    source_sha256 = _sha256_file(source_wav)
    has_lyrics = bool(isinstance(lyrics, str) and lyrics.strip())
    key = derived_key(
        source_sha256=source_sha256,
        max_instrumental_seconds=max_instrumental_seconds,
        has_lyrics=has_lyrics,
        version=version,
    )
    cached = derived_cache_get(
        output_dir,
        key,
        source_sha256=source_sha256,
        max_instrumental_seconds=max_instrumental_seconds,
        has_lyrics=has_lyrics,
        version=version,
    )
    if cached is not None:
        return cached

    samples, sr = _read_mono_float(source_wav, target_rate=SAMPLE_RATE)
    duration = len(samples) / float(sr) if sr > 0 else 0.0
    demucs_job_id: str | None = None
    transcribe_job_id: str | None = None
    timing_source: str = "within_cap"
    demucs_fallback_error: str | None = None

    if vocal_spans is None and duration <= float(max_instrumental_seconds) + 1e-6:
        plan = {
            "trimmed": False,
            "reason": "within_instrumental_cap",
            "original_duration": round(duration, 4),
            "target_duration": round(duration, 4),
            "original_instrumental_seconds": round(duration, 4),
            "kept_instrumental_seconds": round(duration, 4),
            "vocal_spans": [],
            "pieces": [{"start": 0.0, "end": round(duration, 4), "crossfade_in": 0.0}],
            "fade_in_sec": 0.0,
            "fade_out_sec": 0.0,
        }
    else:
        if vocal_spans is None:
            try:
                vocals_bytes, demucs_job_id = separate_vocal_stem(
                    source_wav, title=title, sid=sid, timeout=timeout, event=event
                )
                directory = derived_cache_dir(output_dir, version=version)
                directory.mkdir(parents=True, exist_ok=True)
                fd, tmp_v = tempfile.mkstemp(dir=directory, prefix=key + ".", suffix=".vocals.wav")
                try:
                    with os.fdopen(fd, "wb") as handle:
                        handle.write(vocals_bytes)
                        handle.flush()
                        os.fsync(handle.fileno())
                    detected_spans = detect_vocal_spans(Path(tmp_v), source_wav)
                finally:
                    Path(tmp_v).unlink(missing_ok=True)
                timing_source = "demucs"
            except MusicGenerationError as demucs_err:
                if not has_lyrics:
                    raise
                demucs_fallback_error = str(demucs_err)
                try:
                    detected_spans, transcribe_job_id = detect_vocal_spans_via_transcribe(
                        source_wav, duration, title=title, sid=sid, timeout=timeout, event=event
                    )
                except MusicGenerationError as stt_err:
                    raise MusicGenerationError(
                        f"{demucs_err}; whisper transcribe fallback also failed: {stt_err}"
                    ) from stt_err
                timing_source = "whisper_transcribe"
        else:
            detected_spans = list(vocal_spans)
            timing_source = "supplied"
        if has_lyrics and not detected_spans:
            raise MusicGenerationError(
                f"no vocal spans detected in overlong sung cue {title or sid!r} "
                f"({duration:.2f}s > {float(max_instrumental_seconds):.2f}s); "
                f"original raw wav preserved at {source_wav}"
            )
        plan = plan_instrumental_trim(
            duration,
            detected_spans,
            max_instrumental_seconds=max_instrumental_seconds,
            preserve_missing_vocals=has_lyrics,
        )

    out_wav, sidecar_path = derived_cache_paths(output_dir, key, version=version)
    render_trimmed_wav(source_wav, plan, out_wav)
    out_samples, out_sr = _read_mono_float(out_wav, target_rate=SAMPLE_RATE)
    derived_duration = len(out_samples) / float(out_sr) if out_sr > 0 else 0.0
    sidecar = {
        "version": int(version),
        "derived_key": key,
        "song_id": sid,
        "title": title,
        "source_wav": source_wav.name,
        "source_sha256": source_sha256,
        "derived_sha256": _sha256_file(out_wav),
        "max_instrumental_seconds": round(float(max_instrumental_seconds), 4),
        "has_lyrics": has_lyrics,
        "timing_source": timing_source,
        "demucs_job_id": demucs_job_id,
        "transcribe_job_id": transcribe_job_id,
        **({"demucs_fallback_error": demucs_fallback_error} if demucs_fallback_error else {}),
        "derived_duration": round(derived_duration, 4),
        "plan": plan,
    }
    sidecar_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_json = tempfile.mkstemp(dir=sidecar_path.parent, prefix=key + ".", suffix=".tmp.json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(sidecar, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_json, sidecar_path)
    finally:
        Path(tmp_json).unlink(missing_ok=True)
    return out_wav
