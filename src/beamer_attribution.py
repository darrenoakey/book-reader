"""Speaker attribution through Beamer (opencode-go/beam-contributor) via the AgentD3 chat route.

Quality-first replacement for the Scriptor first pass: every attribution chunk goes to
Beamer, never to the fine-tuned Scriptor model, and there is no paid/provider/model substitute —
a failed call retries on the same route or the chapter fails closed.

Transport is the approved AgentD3 chat API (``agentd3-cli chat`` against the local daemon),
exactly as proven in the attribution benchmark (/tmp/brbench/oc_run.py): the daemon's JSON
reports both requested_model and model, and they must match the configured address
byte-for-byte, so a generic-middleman substitution fails loudly instead of silently
downgrading quality.

Prompt construction, JSONL parsing and source-slice partitioning are imported unchanged from
src.scriptor_attribution, so every returned line is an exact slice of the chapter and
"".join(lines) == chapter byte-for-byte whatever the model emits.

Concurrency model
-----------------
Passages inside one chapter form a strict context chain: passage i+1's prompt includes the
assembled script lines of passage i, so within a chapter calls run sequentially — that is the
"required cast/context ready" dependency and it is never speculated. Independent units are
CHAPTERS (each chapter's attribution depends only on its own text and the fixed speaker list),
and it is across those independent units — within one book and across competing book-reader
jobs on this Mac — that the bounded pipeline runs. The default ceiling is five in-flight
requests GLOBALLY, enforced with a cross-process slot-lock directory, never five per book.
Rate-limit responses back off adaptively and honor Retry-After. Assembly inside a chapter is
always source order; completion order never changes the script. Chunks are cached keyed on
(model, system prompt, user message) so a resume never re-bills a finished chunk and a model
change re-keys everything.
"""

from __future__ import annotations

import asyncio
import fcntl
import hashlib
import json
import os
import re
import subprocess
import time

# injectable pause so tests can observe backoff without real waiting
_pause = time.sleep
import tomllib
from dataclasses import dataclass
from pathlib import Path

from src.scriptor_attribution import (
    NARRATOR,
    SYSTEM_PROMPT,
    Character,
    characters_for,
    clip_previous,
    parse_lines,
    partition_passage,
    passage_bounds,
    select_characters,
    user_message,
)

MODEL = "opencode-go/beam-contributor"
AGENTD3_CLI = "agentd3-cli"
DEFAULT_MAX_IN_FLIGHT = 5
CALL_TIMEOUT_SECONDS = 300
RETRY_BASE_SECONDS = 5.0
RETRY_CAP_SECONDS = 120.0
MAX_CALL_ATTEMPTS = 12
CONFIG_PATH = Path(__file__).resolve().parent.parent / "local" / "config.toml"
RECEIPTS_NAME = "beamer_receipts.jsonl"
WORD = re.compile(r"\w+")


@dataclass(frozen=True)
class BeamerConfig:
    model: str = MODEL
    max_in_flight: int = DEFAULT_MAX_IN_FLIGHT
    timeout_seconds: int = CALL_TIMEOUT_SECONDS
    locks_dir: Path = Path("/tmp/beamer-inflight")


def load_beamer_config(path: Path | None = None) -> BeamerConfig:
    path = path or CONFIG_PATH
    values: dict = {}
    if path.is_file():
        with path.open("rb") as stream:
            values = tomllib.load(stream).get("beamer", {})
    model = str(values.get("model", MODEL))
    if model != MODEL:
        # the exact requested model is the contract; a config typo must not reroute the book
        raise ValueError(f"[beamer] model must be {MODEL!r}, got {model!r}")
    cap = int(values.get("max_in_flight", DEFAULT_MAX_IN_FLIGHT))
    if not 1 <= cap <= DEFAULT_MAX_IN_FLIGHT:
        raise ValueError(f"[beamer] max_in_flight must be 1..{DEFAULT_MAX_IN_FLIGHT}, got {cap}")
    return BeamerConfig(
        model=model,
        max_in_flight=cap,
        timeout_seconds=int(values.get("timeout_seconds", CALL_TIMEOUT_SECONDS)),
        locks_dir=Path(str(values.get("locks_dir", "/tmp/beamer-inflight"))),
    )


def beamer_enabled(path: Path | None = None) -> bool:
    path = path or CONFIG_PATH
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        return tomllib.load(stream).get("beamer", {}).get("enabled", False) is True


# ##################################################################
# global in-flight ceiling
# Slot files <locks_dir>/slot-<n>.lock are flock-held for the duration of one request. Every
# book-reader process on this Mac competes for the same slots, so the ceiling is global across
# jobs on the shared route. A lower configured cap only ever shrinks a process's own take.
class InFlightCeiling:
    def __init__(self, config: BeamerConfig):
        self.config = config
        config.locks_dir.mkdir(parents=True, exist_ok=True)
        self._handles: list = []

    def acquire(self) -> int:
        deadline = time.monotonic() + self.config.timeout_seconds
        while True:
            for slot in range(self.config.max_in_flight):
                handle = (self.config.locks_dir / f"slot-{slot}.lock").open("ab")
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    handle.close()
                    continue
                self._handles.append(handle)
                return slot
            if time.monotonic() > deadline:
                raise TimeoutError("beamer in-flight ceiling did not free a slot in time")
            _pause(0.25)

    def release(self) -> None:
        if self._handles:
            handle = self._handles.pop()
            fcntl.flock(handle, fcntl.LOCK_UN)
            handle.close()

    def __enter__(self) -> int:
        return self.acquire()

    def __exit__(self, *exc) -> None:
        self.release()


# ##################################################################
# one beamer call
class BeamerError(RuntimeError):
    pass


@dataclass
class BeamerResult:
    content: str
    served_model: str
    latency_ms: float
    input_tokens: int | None
    output_tokens: int | None
    attempts: int
    retry_after_seen: float | None = None


def _retry_after_from(stderr: str) -> float | None:
    match = re.search(r"retry[- ]after[:\s]+(\d+(?:\.\d+)?)", stderr, re.IGNORECASE)
    return float(match.group(1)) if match else None


def _is_rate_limited(stderr: str) -> bool:
    return bool(re.search(r"\b(429|rate.?limit|too many requests)\b", stderr, re.IGNORECASE))


def _backoff(attempt: int, retry_after: float | None) -> None:
    delay = retry_after if retry_after is not None else min(RETRY_CAP_SECONDS, RETRY_BASE_SECONDS * (2 ** (attempt - 1)))
    _pause(min(delay, RETRY_CAP_SECONDS))


def beamer_chat(config: BeamerConfig, user_msg: str, system: str = SYSTEM_PROMPT) -> BeamerResult:
    config.locks_dir.mkdir(parents=True, exist_ok=True)
    prompt_file = config.locks_dir / f"prompt-{os.getpid()}-{time.monotonic_ns()}.txt"
    prompt_file.write_text(user_msg, encoding="utf-8")
    attempts = 0
    retry_after_seen: float | None = None
    try:
        while True:
            attempts += 1
            if attempts > MAX_CALL_ATTEMPTS:
                raise BeamerError(f"beamer call failed after {MAX_CALL_ATTEMPTS} attempts (transient route failure)")
            started = time.perf_counter()
            try:
                proc = subprocess.run(  # noqa: PLW1510 -- returncode is the retry signal
                    [
                        AGENTD3_CLI, "chat", "--file", str(prompt_file), "--system", system,
                        "--model", config.model, "--json", "--timeout", f"{config.timeout_seconds}s",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=config.timeout_seconds + 30,
                )
            except subprocess.TimeoutExpired:
                _backoff(attempts, None)
                continue
            latency = (time.perf_counter() - started) * 1000
            if proc.returncode != 0:
                stderr = proc.stderr.strip()
                retry_after = _retry_after_from(stderr)
                if retry_after is not None:
                    retry_after_seen = retry_after
                _backoff(attempts, retry_after if (_is_rate_limited(stderr) or retry_after is not None) else None)
                continue
            try:
                data = json.loads(proc.stdout.strip())
            except json.JSONDecodeError as error:
                raise BeamerError(f"beamer returned non-JSON output: {proc.stdout[:200]!r}") from error
            requested = data.get("requested_model")
            served = data.get("model")
            if requested != config.model or served != config.model:
                raise BeamerError(
                    f"beamer identity mismatch: requested {requested!r} served {served!r}, "
                    f"expected {config.model!r}; refusing a substituted model"
                )
            content = data.get("text")
            if not isinstance(content, str) or not content.strip():
                _backoff(attempts, None)
                continue
            usage = data.get("usage") or {}
            return BeamerResult(
                content=content,
                served_model=served,
                latency_ms=float(data.get("latency_ms", latency)),
                input_tokens=usage.get("input"),
                output_tokens=usage.get("output"),
                attempts=attempts,
                retry_after_seen=retry_after_seen,
            )
    finally:
        prompt_file.unlink(missing_ok=True)


# ##################################################################
# receipts
# one JSONL row per chunk: model identity, hashes, token usage, attempts, latency — enough to
# audit identity/cost per chapter without storing the private passage text itself.
def write_receipt(receipts_path: Path, receipt: dict) -> None:
    receipts_path.parent.mkdir(parents=True, exist_ok=True)
    with receipts_path.open("a", encoding="utf-8") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.write(json.dumps(receipt, ensure_ascii=False, sort_keys=True) + "\n")


# ##################################################################
# chunk cache
# resume/dedup keyed on (model, system prompt, user message): a finished chunk is never
# re-submitted on a resume, and a model change re-keys every chunk.
def _chunk_key(model: str, system: str, user_msg: str) -> str:
    material = json.dumps({"model": model, "system": system, "user": user_msg}, sort_keys=True)
    return hashlib.sha256(material.encode()).hexdigest()


# Per-chunk immutable files: beamer_cache/chunks/<key>.json. One file per chunk, written once
# via a unique temp + os.link (no-clobber atomic), so concurrent chapters and concurrent
# PROCESSES can never overwrite or reset each other's entries — there is no shared dictionary
# and no whole-file rewrite. Resume simply reads whichever chunk files exist.
def _chunks_dir(cache_dir: Path) -> Path:
    return cache_dir / "chunks"


def _chunk_path(cache_dir: Path, key: str) -> Path:
    return _chunks_dir(cache_dir) / f"{key}.json"


def _read_chunk(cache_dir: Path, key: str) -> dict | None:
    path = _chunk_path(cache_dir, key)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        # a torn or unreadable chunk file is treated as absent and re-fetched, never trusted
        return None


def _write_chunk(cache_dir: Path, key: str, record: dict) -> None:
    """Atomic no-clobber publish of one chunk. If a sibling won the race, its bytes stand."""
    chunks = _chunks_dir(cache_dir)
    chunks.mkdir(parents=True, exist_ok=True)
    target = _chunk_path(cache_dir, key)
    temp = chunks / f".{key}.partial-{os.getpid()}-{time.monotonic_ns()}"
    try:
        temp.write_text(json.dumps(record, ensure_ascii=False, sort_keys=True), encoding="utf-8")
        try:
            os.link(temp, target)
        except FileExistsError:
            pass  # a sibling completed the same chunk first; its record is canonical
    finally:
        temp.unlink(missing_ok=True)


# Single-flight ownership: <key>.inflight is created O_CREAT|O_EXCL by the process that will
# make the call. Other processes seeing the marker wait for the chunk file instead of
# duplicating the submission (no double billing). A marker older than the call timeout plus
# margin is reclaimed as stale.
INFLIGHT_STALE_SECONDS = 2 * CALL_TIMEOUT_SECONDS + 120


def _inflight_path(cache_dir: Path, key: str) -> Path:
    return _chunks_dir(cache_dir) / f"{key}.inflight"


def _try_own_chunk(cache_dir: Path, key: str) -> str | None:
    """Take single-flight ownership of one chunk. Returns the ownership token on success,
    None when another process holds a live claim. The token is written into the marker so a
    release can only ever remove the caller's OWN claim."""
    chunks = _chunks_dir(cache_dir)
    chunks.mkdir(parents=True, exist_ok=True)
    marker = _inflight_path(cache_dir, key)
    token = f"{os.getpid()}-{time.monotonic_ns()}"
    try:
        fd = os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        try:
            age = time.time() - marker.stat().st_mtime
        except FileNotFoundError:
            return _try_own_chunk(cache_dir, key)
        if age > INFLIGHT_STALE_SECONDS:
            marker.unlink(missing_ok=True)
            return _try_own_chunk(cache_dir, key)
        return None
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        stream.write(f"{token} {time.time()}\n")
    return token


def _release_chunk_ownership(cache_dir: Path, key: str, token: str) -> None:
    """Remove the marker only when it still carries THIS owner's token; a stale-reclaim or a
    sibling's fresh claim is never unlinked by someone else."""
    marker = _inflight_path(cache_dir, key)
    try:
        content = marker.read_text(encoding="utf-8")
    except FileNotFoundError:
        return
    if content.split()[0] == token:
        marker.unlink(missing_ok=True)


def _await_chunk(cache_dir: Path, key: str, timeout_seconds: float) -> dict | None:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        record = _read_chunk(cache_dir, key)
        if record is not None:
            return record
        if not _inflight_path(cache_dir, key).exists():
            return _read_chunk(cache_dir, key)
        time.sleep(0.5)
    return _read_chunk(cache_dir, key)


# ##################################################################
# chapter partition
# Sequential across the chapter's passage chain (context dependency), with the global ceiling
# held around each call and chunk-level cache/receipts. Chapter-level parallelism comes from
# the caller (generate_all_scripts gathers chapters concurrently), bounded by the same ceiling.
def partition_chapter_beamer(
    text: str,
    characters: list[Character],
    config: BeamerConfig | None = None,
    history: list[tuple[str, str]] | None = None,
    cache_dir: Path | None = None,
    receipts_path: Path | None = None,
    ceiling: InFlightCeiling | None = None,
) -> list[tuple[str, str]]:
    config = config or load_beamer_config()
    allowed = {NARRATOR, "unknown"} | {c.id for c in characters}
    history = list(history or [])
    result: list[tuple[str, str]] = []
    ceiling = ceiling or InFlightCeiling(config)

    for index, (start, end) in enumerate(passage_bounds(text)):
        raw = text[start:end]
        if not WORD.search(raw):
            result.append((NARRATOR, raw))
            continue
        listed = select_characters(characters, raw, history)
        user_msg = user_message(listed, clip_previous(history[-10:]), raw.strip())
        key = _chunk_key(config.model, SYSTEM_PROMPT, user_msg)
        cached = _read_chunk(cache_dir, key) if cache_dir else None
        token: str | None = None
        if cached is None and cache_dir:
            token = _try_own_chunk(cache_dir, key)
            if token is None:
                # another process owns this exact chunk right now: wait for its result rather
                # than duplicating the submission (single-flight, no double billing)
                cached = _await_chunk(cache_dir, key, config.timeout_seconds + 60)
                if cached is None:
                    # the owner's claim ended without a result (crash or failure): take
                    # ownership ourselves, then RE-READ after acquiring — a sibling may have
                    # published between our wait expiring and our acquire landing.
                    token = _try_own_chunk(cache_dir, key)
                    if token is None:
                        raise BeamerError(
                            f"chunk {key[:12]} is still owned by another process after waiting; "
                            "failing bounded rather than risking a duplicate submission"
                        )
                    cached = _read_chunk(cache_dir, key)
        if cached is not None:
            content = cached["content"]
            meta = {k: v for k, v in cached.items() if k != "content"}
            from_cache = True
            if token is not None and cache_dir:
                # we acquired ownership but the result was already published: nothing to do,
                # just drop our claim
                _release_chunk_ownership(cache_dir, key, token)
                token = None
        if cached is None:
            try:
                with ceiling:
                    outcome = beamer_chat(config, user_msg)
                content = outcome.content
                meta = {
                    "served_model": outcome.served_model,
                    "latency_ms": outcome.latency_ms,
                    "input_tokens": outcome.input_tokens,
                    "output_tokens": outcome.output_tokens,
                    "attempts": outcome.attempts,
                    "retry_after_seen": outcome.retry_after_seen,
                }
                from_cache = False
                if cache_dir:
                    # publish BEFORE releasing the claim, so a waiter never sees the
                    # no-marker/no-result window
                    _write_chunk(cache_dir, key, {"content": content, **meta})
            finally:
                if token is not None and cache_dir:
                    _release_chunk_ownership(cache_dir, key, token)
        if receipts_path:
            write_receipt(
                receipts_path,
                {
                    "chunk": index,
                    "model": config.model,
                    "chunk_key": key,
                    "source_words": len(WORD.findall(raw)),
                    "prompt_sha256": hashlib.sha256(user_msg.encode()).hexdigest(),
                    "response_sha256": hashlib.sha256(content.encode()).hexdigest(),
                    "cached": from_cache,
                    **meta,
                },
            )
        pieces = partition_passage(raw, parse_lines(content, allowed))
        result.extend(pieces)
        history.extend((s, " ".join(p.split())) for s, p in pieces if WORD.search(p))
    return result


# ##################################################################
# classify entry point
# mirrors classify_spans_scriptor so the dispatcher can swap engines without other changes.
async def classify_spans_beamer(
    text: str,
    speaker_ids: list[str],
    approved_aliases: dict[str, str] | None = None,
    scoped_references: list[dict] | None = None,
    names: dict[str, str] | None = None,
    project_dir: Path | None = None,
) -> list[dict]:
    from src.hourly_spans import immutable_spans, scoped_reference_notes

    spans = immutable_spans(text)
    speakers = set(speaker_ids)
    if "narrator" not in speakers:
        raise ValueError("speaker list needs narrator")
    scoped_reference_notes(text, spans, speakers, scoped_references)
    characters = characters_for(sorted(speakers), names, approved_aliases)
    config = load_beamer_config()
    cache_dir = project_dir / "beamer_cache" if project_dir else None
    receipts = project_dir / RECEIPTS_NAME if project_dir else None
    lines = await asyncio.to_thread(partition_chapter_beamer, text, characters, config, None, cache_dir, receipts)
    script = [{speaker if speaker in speakers else "narrator": piece} for speaker, piece in lines]
    if "".join(next(iter(line.values())) for line in script) != text:
        raise ValueError("beamer attribution did not reconstruct the chapter exactly")
    return script


def beamer_label(path: Path | None = None) -> dict[str, str]:
    return {"engine": "beamer", "model": load_beamer_config(path).model}
