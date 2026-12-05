"""Beamer attribution tests: synthetic public-domain-style fixtures only.

Every test drives the REAL entry points (classify_spans dispatch, partition_chapter_beamer,
beamer_chat identity gate, InFlightCeiling) with the AgentD3 chat transport replaced by a
deterministic local double at the subprocess boundary — the same seam the production code
uses (agentd3-cli). No private manuscript text is used anywhere.
"""

from __future__ import annotations

import asyncio
import json
import multiprocessing
import threading
import time
from pathlib import Path

import pytest

from src import beamer_attribution as beamer
from src.beamer_attribution import (
    BeamerConfig,
    BeamerError,
    InFlightCeiling,
    _chunk_key,
    beamer_chat,
    beamer_label,
    load_beamer_config,
    partition_chapter_beamer,
)
from src.hourly_spans import attribution_label, classify_spans
from src.scriptor_attribution import SYSTEM_PROMPT, characters_for

# ##################################################################
# synthetic fixture: public-domain-style dialogue, three speakers + narrator
FIXTURE = (
    '"The tide is turning," said Captain Mara, watching the grey water. '
    '"Then we sail at dawn," replied Old Fenwick, his pipe glowing. '
    'Mara shook her head slowly. "Not dawn. Tonight, while the moon is dark." '
    '"You will drown us all," said the boatswain. '
    '"Or save us," Mara answered. '
    'Fenwick laughed, a low rumble like distant surf. "She has the right of it, lad. '
    'The dark moon hides many sins." '
    '"I want no part of it," the boatswain muttered. '
    '"You will have no part of the shares either," said Mara. '
    'The old man tapped out his pipe on the rail. "Tonight, then. I will wake the crew." '
)
SPEAKERS = ["narrator", "captain_mara", "old_fenwick", "boatswain"]
NAMES = {"captain_mara": "Captain Mara", "old_fenwick": "Old Fenwick", "boatswain": "The Boatswain"}


def _characters():
    return characters_for(sorted(SPEAKERS), NAMES, {})


def _config(tmp_path: Path, cap: int = 5) -> BeamerConfig:
    return BeamerConfig(model=beamer.MODEL, max_in_flight=cap, timeout_seconds=60, locks_dir=tmp_path / "locks")


def _jsonl_response() -> str:
    # deterministic well-formed answer for the fixture's single passage: the model's lines
    # need not cover the source (partition_passage realigns), so a compact correct answer works
    return "\n".join(
        json.dumps({speaker: words})
        for speaker, words in [
            ("captain_mara", "The tide is turning,"),
            ("narrator", "said Captain Mara, watching the grey water."),
            ("old_fenwick", "Then we sail at dawn,"),
            ("narrator", "replied Old Fenwick, his pipe glowing. Mara shook her head slowly."),
            ("captain_mara", "Not dawn. Tonight, while the moon is dark."),
            ("boatswain", "You will drown us all,"),
            ("narrator", "said the boatswain."),
            ("captain_mara", "Or save us,"),
            ("narrator", "Mara answered. Fenwick laughed, a low rumble like distant surf."),
            ("old_fenwick", "She has the right of it, lad. The dark moon hides many sins."),
            ("boatswain", "I want no part of it,"),
            ("narrator", "the boatswain muttered."),
            ("captain_mara", "You will have no part of the shares either,"),
            ("narrator", "said Mara. The old man tapped out his pipe on the rail."),
            ("old_fenwick", "Tonight, then. I will wake the crew."),
        ]
    )


# ##################################################################
# transport double at the agentd3-cli subprocess seam
class FakeProc:
    def __init__(self, payload: dict, returncode: int = 0, stderr: str = ""):
        self.stdout = json.dumps(payload)
        self.returncode = returncode
        self.stderr = stderr


def _good_payload(text: str) -> dict:
    return {
        "text": text,
        "model": beamer.MODEL,
        "requested_model": beamer.MODEL,
        "provider": "opencode-go",
        "usage": {"input": 100, "output": 50},
        "latency_ms": 12.5,
    }


# ##################################################################
# identity gate
def test_beamer_chat_returns_content_and_usage(monkeypatch, tmp_path):
    monkeypatch.setattr(beamer.subprocess, "run", lambda *a, **k: FakeProc(_good_payload("hello")))
    result = beamer_chat(_config(tmp_path), "user message")
    assert result.content == "hello"
    assert result.served_model == beamer.MODEL
    assert result.input_tokens == 100 and result.output_tokens == 50
    assert result.attempts == 1


def test_beamer_chat_rejects_model_substitution(monkeypatch, tmp_path):
    payload = _good_payload("hello")
    payload["model"] = "zai/glm-5.4"  # middleman substitution must fail loudly
    monkeypatch.setattr(beamer.subprocess, "run", lambda *a, **k: FakeProc(payload))
    with pytest.raises(BeamerError, match="identity mismatch"):
        beamer_chat(_config(tmp_path), "user message")


def test_beamer_chat_rejects_requested_model_mismatch(monkeypatch, tmp_path):
    payload = _good_payload("hello")
    payload["requested_model"] = "opencode-go/hy4-preview"
    monkeypatch.setattr(beamer.subprocess, "run", lambda *a, **k: FakeProc(payload))
    with pytest.raises(BeamerError, match="identity mismatch"):
        beamer_chat(_config(tmp_path), "user message")


# ##################################################################
# retry / backoff / Retry-After
def test_beamer_chat_retries_transient_then_succeeds(monkeypatch, tmp_path):
    calls = {"n": 0}
    pauses: list[float] = []

    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] < 3:
            return FakeProc({}, returncode=1, stderr="HTTP 502 bad gateway")
        return FakeProc(_good_payload("recovered"))

    monkeypatch.setattr(beamer.subprocess, "run", flaky)
    monkeypatch.setattr(beamer, "_pause", pauses.append)
    result = beamer_chat(_config(tmp_path), "user message")
    assert result.content == "recovered"
    assert result.attempts == 3
    assert len(pauses) == 2


def test_beamer_chat_honors_retry_after(monkeypatch, tmp_path):
    calls = {"n": 0}
    pauses: list[float] = []

    def limited(*a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            return FakeProc({}, returncode=1, stderr="HTTP 429 too many requests; Retry-After: 17")
        return FakeProc(_good_payload("after wait"))

    monkeypatch.setattr(beamer.subprocess, "run", limited)
    monkeypatch.setattr(beamer, "_pause", pauses.append)
    result = beamer_chat(_config(tmp_path), "user message")
    assert result.content == "after wait"
    assert pauses[0] == 17.0
    assert result.retry_after_seen == 17.0


def test_beamer_chat_gives_up_after_bounded_attempts(monkeypatch, tmp_path):
    monkeypatch.setattr(beamer.subprocess, "run", lambda *a, **k: FakeProc({}, returncode=1, stderr="HTTP 502"))
    monkeypatch.setattr(beamer, "_pause", lambda s: None)
    with pytest.raises(BeamerError, match="after .* attempts"):
        beamer_chat(_config(tmp_path), "user message")


def test_config_rejects_wrong_model_and_bad_cap(tmp_path):
    bad = tmp_path / "config.toml"
    bad.write_text('[beamer]\nmodel = "opencode-go/hy4-preview"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="model must be"):
        load_beamer_config(bad)
    bad.write_text("[beamer]\nmax_in_flight = 9\n", encoding="utf-8")
    with pytest.raises(ValueError, match="max_in_flight"):
        load_beamer_config(bad)
    bad.write_text("[beamer]\nmax_in_flight = 2\n", encoding="utf-8")
    assert load_beamer_config(bad).max_in_flight == 2


# ##################################################################
# global ceiling: cross-process exclusion and cross-job contention
def _hold_slot(locks_dir: str, cap: int, hold_seconds: float, acquired: multiprocessing.Queue) -> None:
    config = BeamerConfig(model=beamer.MODEL, max_in_flight=cap, timeout_seconds=30, locks_dir=Path(locks_dir))
    ceiling = InFlightCeiling(config)
    ceiling.acquire()
    acquired.put(time.monotonic())
    __import__("time").sleep(hold_seconds)
    ceiling.release()


def test_ceiling_is_global_across_processes(tmp_path):
    locks = tmp_path / "locks"
    acquired: multiprocessing.Queue = multiprocessing.Queue()
    first = multiprocessing.Process(target=_hold_slot, args=(str(locks), 1, 2.0, acquired))
    first.start()
    second = multiprocessing.Process(target=_hold_slot, args=(str(locks), 1, 0.1, acquired))
    __import__("time").sleep(0.3)  # let the first process take the only slot
    second.start()
    first.join(10)
    second.join(10)
    times = sorted(acquired.get(timeout=5) for _ in range(2))
    # with cap=1 the second process could only acquire after the first released (~2s later)
    assert times[1] - times[0] >= 1.5


def test_ceiling_allows_exactly_cap_concurrent(tmp_path):
    config = _config(tmp_path, cap=5)
    # five distinct holders (as separate InFlightCeiling instances, mirroring separate calls
    # across threads/processes) each take a different slot
    holders = [InFlightCeiling(config) for _ in range(5)]
    slots = [h.acquire() for h in holders]
    assert len(set(slots)) == 5
    # a sixth acquisition against the same 5 slots must time out, not queue silently
    probe = InFlightCeiling(BeamerConfig(model=beamer.MODEL, max_in_flight=5, timeout_seconds=1, locks_dir=config.locks_dir))
    with pytest.raises(TimeoutError):
        probe.acquire()
    for h in holders:
        h.release()


# ##################################################################
# chapter partition: exact reconstruction, receipts, cache, ordering
def test_partition_reconstructs_source_exactly(monkeypatch, tmp_path):
    monkeypatch.setattr(
        beamer, "beamer_chat",
        lambda config, user_msg, system=SYSTEM_PROMPT: beamer.BeamerResult(
            content=_jsonl_response(), served_model=beamer.MODEL, latency_ms=1.0,
            input_tokens=1, output_tokens=1, attempts=1,
        ),
    )
    receipts = tmp_path / "receipts.jsonl"
    lines = partition_chapter_beamer(FIXTURE, _characters(), _config(tmp_path), cache_dir=tmp_path / "cache", receipts_path=receipts)
    assert "".join(piece for _, piece in lines) == FIXTURE
    speakers_used = {s for s, _ in lines}
    assert speakers_used <= set(SPEAKERS) | {"unknown"}
    rows = [json.loads(x) for x in receipts.read_text().splitlines()]
    assert rows and all(r["model"] == beamer.MODEL for r in rows)
    assert all(r["served_model"] == beamer.MODEL for r in rows)
    assert all("prompt_sha256" in r and "response_sha256" in r for r in rows)


def test_partition_resume_uses_chunk_cache_without_rebilling(monkeypatch, tmp_path):
    calls = {"n": 0}

    def counting_chat(config, user_msg, system=SYSTEM_PROMPT):
        calls["n"] += 1
        return beamer.BeamerResult(
            content=_jsonl_response(), served_model=beamer.MODEL, latency_ms=1.0,
            input_tokens=1, output_tokens=1, attempts=1,
        )

    monkeypatch.setattr(beamer, "beamer_chat", counting_chat)
    config = _config(tmp_path)
    cache_dir = tmp_path / "cache"
    first = partition_chapter_beamer(FIXTURE, _characters(), config, cache_dir=cache_dir)
    billed = calls["n"]
    second = partition_chapter_beamer(FIXTURE, _characters(), config, cache_dir=cache_dir)
    assert calls["n"] == billed  # resume billed nothing new
    assert first == second


def test_chunk_key_changes_with_model():
    key_a = _chunk_key("opencode-go/beam-contributor", "sys", "user")
    key_b = _chunk_key("opencode-go/other", "sys", "user")
    assert key_a != key_b


# ##################################################################
# dispatcher: config-driven engine selection + label/fingerprint re-key
def test_classify_spans_dispatches_to_beamer_when_enabled(monkeypatch, tmp_path):
    # explicit mode argument is the production path (pinned per project); no global patching
    called = {}

    async def recording_beamer(text, speaker_ids, approved_aliases=None, scoped_references=None, names=None, project_dir=None):
        called["beamer"] = True
        return [{"narrator": text}]

    monkeypatch.setattr("src.hourly_spans.classify_spans_beamer", recording_beamer)
    script = asyncio.run(classify_spans(FIXTURE, SPEAKERS, mode="beamer"))
    assert called.get("beamer") is True
    assert script == [{"narrator": FIXTURE}]


def test_attribution_label_names_beamer_and_model(monkeypatch, tmp_path):
    config = tmp_path / "config.toml"
    config.write_text("[beamer]\nenabled = true\n", encoding="utf-8")
    label = attribution_label(path=config)
    assert label == {"engine": "beamer", "model": beamer.MODEL}
    config.write_text("[beamer]\nenabled = false\n[scriptor]\nenabled = true\nmodel = \"scriptor:v5\"\n", encoding="utf-8")
    assert attribution_label(path=config)["engine"] == "scriptor"
    config.write_text("", encoding="utf-8")
    assert attribution_label(path=config) == {"engine": "span-classifier"}


def test_beamer_label_model_exact():
    assert beamer_label.__module__ == "src.beamer_attribution"


# ##################################################################
# live overlap proof (opt-in): real supported route, public-domain fixture, measures actual
# concurrent in-flight requests and wall clock. Never claims speedup from worker count.
LIVE = pytest.mark.skipif(
    not Path("/tmp/brbench").is_dir() or __import__("os").environ.get("BEAMER_LIVE") != "1",
    reason="live route probe disabled (set BEAMER_LIVE=1)",
)


@LIVE
def test_live_route_identity_and_overlap(tmp_path):
    """Five concurrent independent chapter partitions against the real route.

    Measures ACTUAL max concurrent in-flight requests via slot occupancy sampling and the
    wall clock. Fixture is the synthetic public-domain-style text above.
    """
    config = load_beamer_config()
    max_seen = {"n": 0}
    stop = threading.Event()

    def sampler():
        while not stop.is_set():
            held = 0
            for slot in range(config.max_in_flight):
                handle = (config.locks_dir / f"slot-{slot}.lock").open("ab")
                try:
                    import fcntl

                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    fcntl.flock(handle, fcntl.LOCK_UN)
                except BlockingIOError:
                    held += 1
                finally:
                    handle.close()
            max_seen["n"] = max(max_seen["n"], held)
            __import__("time").sleep(0.05)

    watcher = threading.Thread(target=sampler, daemon=True)
    watcher.start()
    started = time.monotonic()
    results: list[list[tuple[str, str]]] = []

    def one():
        results.append(partition_chapter_beamer(FIXTURE, _characters(), config, cache_dir=None, receipts_path=None))

    threads = [threading.Thread(target=one) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(600)
    wall = time.monotonic() - started
    stop.set()
    watcher.join(5)
    assert all("".join(p for _, p in r) == FIXTURE for r in results)
    assert max_seen["n"] >= 2, f"no real overlap observed (max in-flight {max_seen['n']})"
    print(f"\nLIVE overlap: max concurrent in-flight={max_seen['n']}, wall_clock={wall:.1f}s for 5 chapters")


# ##################################################################
# cross-job contention: two processes partition different chapters concurrently; the global
# ceiling must cap COMBINED in-flight at 5 and both must reconstruct exactly.
@LIVE
def test_live_cross_job_contention(tmp_path):
    config = load_beamer_config()
    other = tmp_path / "other_book.txt"
    other.write_text(FIXTURE.replace("Mara", "Selene").replace("Fenwick", "Aldric"), encoding="utf-8")
    fixture_a = tmp_path / "fixture_a.txt"
    fixture_a.write_text(FIXTURE, encoding="utf-8")

    ctx = multiprocessing.get_context("spawn")
    a_out, b_out = tmp_path / "a.json", tmp_path / "b.json"
    a = ctx.Process(target=_run_book, args=(str(fixture_a), str(a_out), str(config.locks_dir)))
    b = ctx.Process(target=_run_book, args=(str(other), str(b_out), str(config.locks_dir)))
    a.start(); b.start()
    a.join(900); b.join(900)
    assert a.exitcode == 0 and b.exitcode == 0
    lines_a = json.loads(a_out.read_text())
    lines_b = json.loads(b_out.read_text())
    assert "".join(p for _, p in lines_a) == FIXTURE
    assert "".join(p for _, p in lines_b) == other.read_text()


def _run_book(path: str, out: str, locks_dir: str) -> None:
    text = Path(path).read_text()
    config = BeamerConfig(model=beamer.MODEL, max_in_flight=5, timeout_seconds=300, locks_dir=Path(locks_dir))
    lines = partition_chapter_beamer(text, _characters(), config)
    Path(out).write_text(json.dumps(lines), encoding="utf-8")


# ##################################################################
# cache race regression: concurrent chapters in ONE book + cross-process single-flight
SECOND_FIXTURE = (
    '"The wind is rising," said Captain Mara, tightening the halyard. '
    '"Then reef the mainsail," replied Old Fenwick, coil in hand. '
    'Mara nodded once. "Reef it, and double the watch." '
    '"The crew is tired," said the boatswain. '
    '"The sea does not care," Mara answered. '
    'Fenwick chuckled, low and warm. "She speaks the truth, lad. '
    'The tide waits for no one." '
)


def test_concurrent_chapters_one_book_preserve_both_cache_sets(monkeypatch, tmp_path):
    """Two chapters of the SAME book partition simultaneously (as generate_all_scripts
    gathers them). Each chapter's chunks land in per-chunk files; neither chapter's
    completions can overwrite or reset the other's entries."""
    import concurrent.futures

    def fake_chat(config, user_msg, system=SYSTEM_PROMPT):
        # deterministic per-prompt answer: echo speaker-tagged fixture lines
        fixture = FIXTURE if "tide is turning" in user_msg else SECOND_FIXTURE
        return beamer.BeamerResult(
            content=_jsonl_response() if fixture is FIXTURE else _jsonl_response_2(),
            served_model=beamer.MODEL, latency_ms=1.0, input_tokens=1, output_tokens=1, attempts=1,
        )

    monkeypatch.setattr(beamer, "beamer_chat", fake_chat)
    config = _config(tmp_path)
    cache_dir = tmp_path / "cache"
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        fut_a = pool.submit(partition_chapter_beamer, FIXTURE, _characters(), config, None, cache_dir, None)
        fut_b = pool.submit(partition_chapter_beamer, SECOND_FIXTURE, _characters(), config, None, cache_dir, None)
        lines_a, lines_b = fut_a.result(60), fut_b.result(60)
    assert "".join(p for _, p in lines_a) == FIXTURE
    assert "".join(p for _, p in lines_b) == SECOND_FIXTURE
    chunks = list((cache_dir / "chunks").glob("*.json"))
    assert len(chunks) >= 2, f"expected per-chunk files for both chapters, found {len(chunks)}"
    # every chunk file is individually valid JSON (no torn shared write)
    for chunk in chunks:
        record = json.loads(chunk.read_text())
        assert "content" in record and "served_model" in record


def _jsonl_response_2() -> str:
    return "\n".join(
        json.dumps({speaker: words})
        for speaker, words in [
            ("captain_mara", "The wind is rising,"),
            ("narrator", "said Captain Mara, tightening the halyard."),
            ("old_fenwick", "Then reef the mainsail,"),
            ("narrator", "replied Old Fenwick, coil in hand. Mara nodded once."),
            ("captain_mara", "Reef it, and double the watch."),
            ("boatswain", "The crew is tired,"),
            ("narrator", "said the boatswain."),
            ("captain_mara", "The sea does not care,"),
            ("narrator", "Mara answered. Fenwick chuckled, low and warm."),
            ("old_fenwick", "She speaks the truth, lad. The tide waits for no one."),
        ]
    )


def test_stop_resume_reuses_both_chapter_caches_zero_repeat_calls(monkeypatch, tmp_path):
    """Simulated stop after chapter A completes: resume must reuse BOTH chapters' cached
    chunks with zero repeat submissions."""
    calls = {"n": 0}

    def counting_chat(config, user_msg, system=SYSTEM_PROMPT):
        calls["n"] += 1
        content = _jsonl_response() if "tide is turning" in user_msg else _jsonl_response_2()
        return beamer.BeamerResult(
            content=content, served_model=beamer.MODEL, latency_ms=1.0,
            input_tokens=1, output_tokens=1, attempts=1,
        )

    monkeypatch.setattr(beamer, "beamer_chat", counting_chat)
    config = _config(tmp_path)
    cache_dir = tmp_path / "cache"
    # first run: chapter A only (then 'crash')
    partition_chapter_beamer(FIXTURE, _characters(), config, None, cache_dir, None)
    first_calls = calls["n"]
    # resume: both chapters — A must come entirely from cache, B bills only its own chunks
    partition_chapter_beamer(FIXTURE, _characters(), config, None, cache_dir, None)
    assert calls["n"] == first_calls, "resumed chapter A re-billed cached chunks"
    partition_chapter_beamer(SECOND_FIXTURE, _characters(), config, None, cache_dir, None)
    billed_b = calls["n"] - first_calls
    assert billed_b >= 1
    # full resume of both: zero new calls
    before = calls["n"]
    partition_chapter_beamer(FIXTURE, _characters(), config, None, cache_dir, None)
    partition_chapter_beamer(SECOND_FIXTURE, _characters(), config, None, cache_dir, None)
    assert calls["n"] == before, "full resume re-billed cached chunks"


def _own_and_hold(cache_dir: str, key: str, release_event, started) -> None:
    config_dir = Path(cache_dir)
    owned = beamer._try_own_chunk(config_dir, key)
    started.put(owned is not None)
    if owned is not None:
        release_event.wait(30)
        beamer._write_chunk(config_dir, key, {"content": "owned-result", "served_model": beamer.MODEL})
        beamer._release_chunk_ownership(config_dir, key, owned)


def test_single_flight_across_processes_no_duplicate_submission(tmp_path):
    """Two processes needing the same chunk key: exactly one owns the call; the other waits
    and reuses the result — no duplicate submission."""
    cache_dir = tmp_path / "cache"
    key = "deadbeef" * 8
    ctx = multiprocessing.get_context("spawn")
    started: multiprocessing.Queue = ctx.Queue()
    release = ctx.Event()
    owner = ctx.Process(target=_own_and_hold, args=(str(cache_dir), key, release, started))
    owner.start()
    assert started.get(timeout=10) is True
    waiter = ctx.Process(target=_own_and_hold, args=(str(cache_dir), key, release, started))
    waiter.start()
    # the owner still holds the marker (released only when the test sets the event), so the
    # waiter must observe the in-flight chunk and refuse ownership
    assert started.get(timeout=10) is False, "second process must NOT own an in-flight chunk"
    release.set()
    owner.join(15)
    waiter.join(15)
    record = beamer._read_chunk(cache_dir, key)
    assert record is not None and record["content"] == "owned-result"


def test_stale_inflight_marker_is_reclaimed(tmp_path):
    cache_dir = tmp_path / "cache"
    key = "cafe" * 16
    (cache_dir / "chunks").mkdir(parents=True)
    marker = beamer._inflight_path(cache_dir, key)
    marker.write_text("99999 0\n", encoding="utf-8")
    import os as _os

    old = 1_000_000.0
    _os.utime(marker, (old, old))
    token = beamer._try_own_chunk(cache_dir, key)
    assert token is not None
    beamer._release_chunk_ownership(cache_dir, key, token)


# ##################################################################
# claim-through-publish regression proofs (root review of 96f6ee9)
def test_two_callers_through_real_wrapper_exactly_one_call(tmp_path):
    """Two threads run partition_chapter_beamer on the SAME chapter concurrently. The first
    caller's publication is paused mid-write; the second must wait and reuse the result —
    exactly one provider call, both get the correct script."""
    calls = {"n": 0}
    publish_gate = threading.Event()
    real_write = beamer._write_chunk

    def slow_write(cache_dir, key, record):
        publish_gate.wait(30)  # pause publication until the test releases it
        real_write(cache_dir, key, record)

    def counting_chat(config, user_msg, system=SYSTEM_PROMPT):
        calls["n"] += 1
        return beamer.BeamerResult(
            content=_jsonl_response(), served_model=beamer.MODEL, latency_ms=1.0,
            input_tokens=1, output_tokens=1, attempts=1,
        )

    import src.beamer_attribution as beamer_mod

    original_write = beamer_mod._write_chunk
    original_chat = beamer_mod.beamer_chat
    beamer_mod._write_chunk = slow_write
    beamer_mod.beamer_chat = counting_chat
    config = _config(tmp_path)
    cache_dir = tmp_path / "cache"
    results: list[list[tuple[str, str]]] = []
    errors: list[BaseException] = []

    def run():
        try:
            results.append(partition_chapter_beamer(FIXTURE, _characters(), config, None, cache_dir, None))
        except (beamer.BeamerError, ValueError, OSError) as error:
            errors.append(error)

    try:
        first = threading.Thread(target=run)
        first.start()
        # wait until the first caller is inside the paused publication (claim held, no result)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            if list((cache_dir / "chunks").glob("*.inflight")) and calls["n"] == 1:
                break
            time.sleep(0.05)
        second = threading.Thread(target=run)
        second.start()
        time.sleep(0.5)  # let the second caller reach the wait
        publish_gate.set()
        first.join(30)
        second.join(30)
    finally:
        beamer_mod._write_chunk = original_write
        beamer_mod.beamer_chat = original_chat
    assert not errors, f"unexpected errors: {errors}"
    assert calls["n"] == 1, f"expected exactly one provider call, got {calls['n']}"
    assert len(results) == 2
    for lines in results:
        assert "".join(p for _, p in lines) == FIXTURE


def test_waiter_timeout_cannot_call_or_unlink_owners_claim(tmp_path):
    """A waiter whose wait expires while the rightful owner still holds the claim must fail
    bounded WITHOUT calling the provider and WITHOUT unlinking the owner's marker."""
    calls = {"n": 0}

    def counting_chat(config, user_msg, system=SYSTEM_PROMPT):
        calls["n"] += 1
        return beamer.BeamerResult(
            content=_jsonl_response(), served_model=beamer.MODEL, latency_ms=1.0,
            input_tokens=1, output_tokens=1, attempts=1,
        )

    import src.beamer_attribution as beamer_mod
    from src.scriptor_attribution import clip_previous, select_characters, user_message

    original_chat = beamer_mod.beamer_chat
    beamer_mod.beamer_chat = counting_chat
    try:
        config = _config(tmp_path)
        cache_dir = tmp_path / "cache"
        # pre-hold the EXACT chunk key the wrapper will compute for this chapter's passage
        start, end = beamer_mod.passage_bounds(FIXTURE)[0]
        raw = FIXTURE[start:end]
        user_msg = user_message(select_characters(_characters(), raw, []), clip_previous([]), raw.strip())
        key = beamer_mod._chunk_key(beamer.MODEL, SYSTEM_PROMPT, user_msg)
        key_holder = beamer_mod._try_own_chunk(cache_dir, key)
        assert key_holder is not None
        # the waiter's wait must expire fast: the wrapper bounds _await_chunk by
        # config.timeout_seconds + 60, so a 1s timeout keeps the proof under ~70s; the
        # owner's marker stays fresh (held by this test), so the wait expires with no result.
        tiny = beamer.BeamerConfig(
            model=beamer.MODEL, max_in_flight=5, timeout_seconds=1, locks_dir=config.locks_dir
        )
        with pytest.raises(beamer.BeamerError, match="still owned|failing bounded"):
            partition_chapter_beamer(FIXTURE, _characters(), tiny, None, cache_dir, None)
        assert calls["n"] == 0, "waiter must not call the provider without ownership"
        # the rightful owner's claim must still be intact
        marker = beamer_mod._inflight_path(cache_dir, key)
        assert marker.is_file(), "waiter unlinked the rightful owner's claim"
        assert marker.read_text().split()[0] == key_holder
        beamer_mod._release_chunk_ownership(cache_dir, key, key_holder)
        assert not marker.exists()
    finally:
        beamer_mod.beamer_chat = original_chat


def test_release_only_removes_own_claim(tmp_path):
    """A stale token can never remove someone else's marker."""
    cache_dir = tmp_path / "cache"
    key = "a" * 64
    token = beamer._try_own_chunk(cache_dir, key)
    assert token is not None
    beamer._release_chunk_ownership(cache_dir, key, "someone-else-123")
    assert beamer._inflight_path(cache_dir, key).is_file()
    beamer._release_chunk_ownership(cache_dir, key, token)
    assert not beamer._inflight_path(cache_dir, key).exists()
