import logging
import os
import time
from pathlib import Path

from arbiter_client import ArbiterClient, ArbiterError

log = logging.getLogger(__name__)

MAX_RETRIES = 100000
RETRY_BACKOFF_SEC = 5

# Talk to the arbiter server on spark directly. The default ArbiterClient base
# is a local proxy (localhost:8399) that isn't always running; for TTS we only
# need submit/poll/result and (with force=True) results come back inline as
# base64, so a direct connection needs no local mount/proxy service.
ARBITER_BASE = os.environ.get("ARBITER_BASE", "http://10.0.0.254:8400")


def _client(timeout: float = 60) -> ArbiterClient:
    return ArbiterClient(base_url=ARBITER_BASE, timeout=timeout)


# ##################################################################
# sanitize provenance
# compact human provenance to a safe, bounded printable field without changing the job's prompt or source text.
def sanitize_why(why: str | None) -> str | None:
    if why is None:
        return None
    printable = "".join(character if ord(character) >= 32 and ord(character) != 127 else " " for character in why)
    return " ".join(printable.split()).encode("utf-8")[:256].decode("utf-8", "ignore")


# ##################################################################
# submit
# submit a job of given type, retrying only transient failures; malformed client payloads must fail closed immediately.
def _submit(client: ArbiterClient, job_type: str, params: dict, why: str | None = None) -> str:
    # who/why provenance is independently normalized: story/scene text remains untouched in params.
    reason = sanitize_why(why)
    last_err: Exception | None = None
    for attempt in range(MAX_RETRIES):
        try:
            return client.submit(job_type, who="book-reader", why=reason, **params)
        except ArbiterError as error:
            if 400 <= error.status_code < 500:
                raise RuntimeError(f"submit {job_type} rejected with HTTP {error.status_code}: {error}") from error
            last_err = error
        except (ConnectionError, OSError) as error:
            last_err = error
        wait = min(RETRY_BACKOFF_SEC * (attempt + 1), 60)
        log.warning(
            "submit %s attempt %d/%d failed: %s — retrying in %ds", job_type, attempt + 1, MAX_RETRIES, last_err, wait
        )
        time.sleep(wait)
    raise RuntimeError(f"submit {job_type} failed after {MAX_RETRIES} attempts: {last_err}")


# ##################################################################
# write job wav
# single write boundary for every synthesized line wav: require the exact frame
# count declared by the engine before any bytes land, then write atomically and
# bind a lexicon job's provenance sidecar immediately so a completed line is a
# resumable cache hit instead of an unbound wav that resume deletes as untrusted.
def _write_job_wav(job: dict, frames: bytes, params, expected_frames: int) -> None:
    from src.audio_synth import write_line_wav

    if isinstance(expected_frames, bool) or not isinstance(expected_frames, int) or expected_frames < 0:
        raise ValueError(f"invalid expected frame count for {job['output_path'].name}: {expected_frames!r}")
    expected_bytes = expected_frames * params.nchannels * params.sampwidth
    if len(frames) != expected_bytes:
        raise ValueError(
            f"truncated wav payload for {job['output_path'].name}: {len(frames)} bytes, expected {expected_bytes} "
            f"bytes for {expected_frames} frames"
        )
    write_line_wav(job["output_path"], frames, params, job)


# ##################################################################
# fetch
# poll an existing job and write result; on failure resubmit and retry
def _fetch(client: ArbiterClient, job_id: str, job_type: str, params: dict, output_path: Path, job: dict | None = None) -> None:
    """Wait for a job to finish. NEVER resubmit on a mere poll timeout — that
    just pushes the job to the back of the queue and makes things worse.
    Only resubmit if the job is genuinely terminated (failed or cancelled)."""
    current_jid = job_id
    while True:
        try:
            # poll with effectively infinite timeout — keep waiting
            client.poll(current_jid, interval=2.0, timeout=31536000)
            data = client.get_result_bytes(current_jid)
            if len(data) >= 100:
                if job is not None:
                    # parse to wave params so the atomic writer + sidecar
                    # binding at the write boundary applies to this line too
                    import io
                    import wave

                    with wave.open(io.BytesIO(data)) as w:

                        class _P:
                            sampwidth = w.getsampwidth()
                            nchannels = w.getnchannels()
                            framerate = w.getframerate()

                        expected_frames = w.getnframes()
                        frames = w.readframes(expected_frames)
                    _write_job_wav({**job, "output_path": output_path}, frames, _P, expected_frames)
                else:
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                    partial = output_path.with_suffix(output_path.suffix + ".partial")
                    partial.write_bytes(data)
                    partial.replace(output_path)
                return
            log.warning("fetch %s for %s returned empty — resubmitting", job_type, output_path.name)
            current_jid = _submit(client, job_type, params)
        except ArbiterError as e:
            msg = str(e).lower()
            if "failed" in msg or "cancelled" in msg or "timed out" in msg or "not found" in msg:
                # job is dead (or its record vanished server-side) — resubmit a new one
                log.warning("fetch %s for %s: job died (%s) — resubmitting", job_type, output_path.name, e)
                current_jid = _submit(client, job_type, params)
            else:
                # transient connection error — keep polling the same job
                log.warning("fetch %s for %s: transient (%s) — retrying poll", job_type, output_path.name, e)
                time.sleep(5)
        except (ConnectionError, OSError) as e:
            log.warning("fetch %s for %s: connection (%s) — retrying poll", job_type, output_path.name, e)
            time.sleep(5)


# ##################################################################
# tts design to file
# generate a voice from description and save the wav locally
def tts_design_to_file(
    description: str, text: str, output_path: Path, language: str = "English", temperature: float = 0.9
) -> Path:
    if output_path.exists() and output_path.stat().st_size >= 100:
        return output_path
    client = _client(60)
    params = {
        "text": text,
        "instruct": description,
        "language": language,
        "temperature": temperature,
        "force": True,
    }
    jid = _submit(client, "tts-design", params, why=f"narrate {output_path.name}")
    _fetch(client, jid, "tts-design", params, output_path)
    return output_path


# ##################################################################
# tts clone to file
# clone a voice using a pre-registered speaker_id (no ref audio sent)
def tts_clone_to_file(
    speaker_id: str, text: str, output_path: Path, language: str = "English", temperature: float = 0.7
) -> Path:
    if output_path.exists() and output_path.stat().st_size >= 100:
        return output_path
    client = _client(120)
    params = {
        "text": text,
        "speaker_id": speaker_id,
        "language": language,
        "temperature": temperature,
        "force": True,
    }
    jid = _submit(client, "tts-clone", params, why=f"narrate {output_path.name}")
    _fetch(client, jid, "tts-clone", params, output_path)
    return output_path


# ##################################################################
# tts clone many
# submit a batch of tts-clone jobs by speaker_id only — ref audio is
# pre-registered on spark, jobs never carry ref bytes
IN_FLIGHT_WINDOW = 32


def tts_clone_many(
    jobs: list[dict], ref_audio_path: Path, language: str = "English", temperature: float = 0.7
) -> list[Path]:
    """Submit a batch of tts-clone jobs all sharing one staged ref WAV,
    keeping ~IN_FLIGHT_WINDOW jobs in flight at a time using a thread pool
    so arbiter's worker slots stay saturated."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from arbiter_client import stage_file

    from src.audio_synth import line_job_cached

    todo = [j for j in jobs if not line_job_cached(j)]
    if not todo:
        return [j["output_path"] for j in jobs]

    spark_path = stage_file(ref_audio_path, keep_for_seconds=6 * 86400)

    def _do_one(j: dict) -> None:
        client = _client(120)
        params = {
            "text": j["text"],
            "ref_audio_file": spark_path,
            "language": language,
            "temperature": temperature,
            "force": True,
        }
        jid = _submit(client, "tts-clone", params, why=f"narrate {j['output_path'].name}")
        _fetch(client, jid, "tts-clone", params, j["output_path"], job=j)

    print(f"  {len(todo)} jobs, window={IN_FLIGHT_WINDOW}")
    done_count = 0
    with ThreadPoolExecutor(max_workers=IN_FLIGHT_WINDOW) as pool:
        futures = {pool.submit(_do_one, j): j for j in todo}
        for fut in as_completed(futures):
            fut.result()  # propagate exceptions
            done_count += 1
            if done_count % 100 == 0:
                print(f"    {done_count}/{len(todo)} done")

    return [j["output_path"] for j in jobs]


# ##################################################################
# write wav slice
# write a frame-slice of a source wav (raw frames + params) to a new wav,
# preserving the source's exact format (kokoro outputs 24 kHz mono float wav)
def _write_wav_slice(params, frames: bytes, start_frame: int, n_frames: int, out_path: Path) -> None:
    import wave

    sw = params.sampwidth
    nch = params.nchannels
    fb = sw * nch
    seg = frames[start_frame * fb : (start_frame + n_frames) * fb]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_path), "wb") as w:
        w.setnchannels(nch)
        w.setsampwidth(sw)
        w.setframerate(params.framerate)
        w.writeframes(seg)


# ##################################################################
# kokoro batch sizing
# Lines per kokoro job. Batching is essential: the arbiter scheduler adds
# ~seconds of dispatch overhead PER JOB, which dwarfs kokoro's sub-second
# synthesis. ~40 lines/job → jobs run ~10-30s, the scheduler spreads them
# across all kokoro instances, and one novel's audio drops from hours to
# minutes. Result payloads stay small (~1-2 MB) so inline base64 is fine.
KOKORO_BATCH_LINES = 40
KOKORO_BATCH_WINDOW = 16


# ##################################################################
# tts kokoro many
# synthesize many lines by BATCHING them into a few multi-item jobs (each job
# returns one concatenated wav + per-item sample counts), then slicing each
# batch wav back into the individual per-line output WAVs.
def tts_kokoro_many(jobs: list[dict]) -> list[Path]:
    """Each job: {text, voice, speed, output_path}. Fills output_path WAVs."""
    import io
    import wave
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from src.audio_synth import line_job_cached

    todo = [j for j in jobs if not line_job_cached(j)]
    if not todo:
        return [j["output_path"] for j in jobs]

    batches = [todo[i : i + KOKORO_BATCH_LINES] for i in range(0, len(todo), KOKORO_BATCH_LINES)]

    def _do_batch(batch: list[dict]) -> int:
        client = _client(300)
        params = {
            "items": [
                {"text": j["text"], "voice": j.get("voice", "af_heart"), "speed": float(j.get("speed", 1.0))}
                for j in batch
            ],
            "gap_seconds": 0.0,
            "force": True,
        }
        # submit + poll, retrying transient/dead-job failures forever
        while True:
            jid = _submit(client, "tts-kokoro", params, why=f"narrate {len(batch)} lines")
            try:
                res = client.poll(jid, interval=2.0, timeout=31536000)
                meta = res.get("result", {}) if isinstance(res, dict) else {}
                item_samples = meta.get("item_samples")
                data = client.get_result_bytes(jid)
                if not item_samples or len(item_samples) != len(batch) or len(data) < 100:
                    log.warning(
                        "kokoro batch bad result (items=%s, bytes=%d) — resubmitting",
                        item_samples and len(item_samples),
                        len(data),
                    )
                    continue
                with wave.open(io.BytesIO(data)) as w:
                    frames = w.readframes(w.getnframes())

                    class _P:
                        sampwidth = w.getsampwidth()
                        nchannels = w.getnchannels()
                        framerate = w.getframerate()

                gap = int(meta.get("gap_samples", 0))
                off = 0
                fb = _P.sampwidth * _P.nchannels
                for j, n in zip(batch, item_samples):
                    seg = frames[off * fb : (off + n) * fb]
                    _write_job_wav(j, seg, _P, n)
                    off += n + gap
                return len(batch)
            except ArbiterError as e:
                msg = str(e).lower()
                if "failed" in msg or "cancelled" in msg or "timed out" in msg:
                    log.warning("kokoro batch job died (%s) — resubmitting", e)
                    continue
                log.warning("kokoro batch transient (%s) — retrying", e)
                time.sleep(5)
            except (ConnectionError, OSError) as e:
                log.warning("kokoro batch connection (%s) — retrying", e)
                time.sleep(5)

    print(
        f"  {len(todo)} kokoro lines in {len(batches)} batches "
        f"(≤{KOKORO_BATCH_LINES}/job, window={KOKORO_BATCH_WINDOW})"
    )
    done = 0
    with ThreadPoolExecutor(max_workers=KOKORO_BATCH_WINDOW) as pool:
        futures = [pool.submit(_do_batch, b) for b in batches]
        for fut in as_completed(futures):
            done += fut.result()
            print(f"    {done}/{len(todo)} lines done")

    return [j["output_path"] for j in jobs]


# ##################################################################
# tts breeze design to file
# voice-design a single clip from a natural-language description
# (Breeze TTS 2 voice design; cfg_scale 4 strengthens instruction-following)
def tts_breeze_design_to_file(
    description: str, text: str, output_path: Path, seed: int = 42, cfg_scale: float = 4.0
) -> Path:
    if output_path.exists() and output_path.stat().st_size >= 100:
        return output_path
    client = _client(120)
    params = {
        "text": text,
        "instruction": description,
        "cfg_scale": cfg_scale,
        "seed": seed,
        "force": True,
    }
    jid = _submit(client, "tts-breeze", params, why=f"voice design {output_path.name}")
    _fetch(client, jid, "tts-breeze", params, output_path)
    return output_path


# ##################################################################
# breeze batch sizing
# Breeze runs near realtime in eager mode, so a 40-line batch job takes a few
# minutes — well inside max_runtime_seconds — while still amortising the
# scheduler's per-job dispatch overhead exactly like the kokoro batches.
BREEZE_BATCH_LINES = 40
BREEZE_BATCH_WINDOW = 4  # max_concurrent 1 on the model; keep a shallow queue


# ##################################################################
# staged input unreadable
# the one known transient transport denial: HTTP 400 saying a staged input path is unreadable because the file arrived empty.
STAGE_RETRY_LIMIT = 4


def is_empty_staged_input_rejection(error: Exception) -> bool:
    text = str(error).lower()
    return "http 400" in text and "unreadable" in text and "empty" in text


# ##################################################################
# tts breeze many
# synthesize many speaker-attributed lines by BATCHING them into multi-item
# tts-breeze jobs (clone mode: each item carries its character's staged
# reference clip + exact transcript), then slicing the concatenated result
# back into per-line WAVs via item_samples.
def tts_breeze_many(jobs: list[dict], output_dir: Path) -> list[Path]:
    """Each job: {text, speaker, output_path}. Fills output_path WAVs.
    Voices come from breeze_voices.json (prepared by the voices step)."""
    import io
    import wave
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from arbiter_client import stage_file

    from src.audio_synth import line_job_cached
    from src.breeze_voices import load_breeze_manifest

    todo = [j for j in jobs if not line_job_cached(j)]
    if not todo:
        return [j["output_path"] for j in jobs]

    # Only touch the voice manifest when there is real synthesis to do — an
    # all-cached chapter must not require breeze_voices.json to exist.
    manifest = load_breeze_manifest(output_dir)
    ref_voices = [v for v in manifest.values() if isinstance(v, dict) and "ref_wav" in v]
    narrator = manifest.get("narrator") if isinstance(manifest.get("narrator"), dict) and "ref_wav" in manifest["narrator"] else (ref_voices[0] if ref_voices else None)
    if narrator is None:
        raise ValueError(f"no Breeze reference voice available in {output_dir / 'breeze_voices.json'}")

    batches = [todo[i : i + BREEZE_BATCH_LINES] for i in range(0, len(todo), BREEZE_BATCH_LINES)]

    def _do_batch(batch: list[dict]) -> int:
        import zlib

        client = _client(300)

        # Stage this batch's distinct reference clips; the inbox is cleaned
        # after the job, so staging happens per batch, fresh every resubmit.
        def _stage() -> dict:
            staged: dict = {}
            for j in batch:
                speaker = j["speaker"]
                if speaker not in staged:
                    voice = manifest.get(speaker, narrator)
                    staged[speaker] = (stage_file(Path(voice["ref_wav"])), voice["ref_text"])
            return staged

        def _params(staged: dict) -> dict:
            return {
                "items": [
                    {
                        "text": j["text"],
                        "ref_audio_file": staged[j["speaker"]][0],
                        "ref_text": staged[j["speaker"]][1],
                        "seed": zlib.crc32(j["text"].encode("utf-8")) % 100000,
                    }
                    for j in batch
                ],
                "gap_seconds": 0.0,
                "force": True,
            }

        params = _params(_stage())
        stage_failures = 0
        while True:
            try:
                jid = _submit(client, "tts-breeze", params, why=f"narrate {len(batch)} lines")
            except RuntimeError as error:
                stage_failures += 1
                if not is_empty_staged_input_rejection(error) or stage_failures > STAGE_RETRY_LIMIT:
                    raise
                log.warning("breeze staged input arrived empty (%s) — restaging fresh", error)
                time.sleep(2 * stage_failures)
                params = _params(_stage())
                continue
            try:
                res = client.poll(jid, interval=2.0, timeout=31536000)
                meta = res.get("result", {}) if isinstance(res, dict) else {}
                item_samples = meta.get("item_samples")
                data = client.get_result_bytes(jid)
                if not item_samples or len(item_samples) != len(batch) or len(data) < 100:
                    log.warning(
                        "breeze batch bad result (items=%s, bytes=%d) — resubmitting",
                        item_samples and len(item_samples),
                        len(data),
                    )
                    params = _params(_stage())
                    continue
                with wave.open(io.BytesIO(data)) as w:
                    frames = w.readframes(w.getnframes())

                    class _P:
                        sampwidth = w.getsampwidth()
                        nchannels = w.getnchannels()
                        framerate = w.getframerate()

                gap = int(meta.get("gap_samples", 0))
                off = 0
                fb = _P.sampwidth * _P.nchannels
                for j, n in zip(batch, item_samples):
                    seg = frames[off * fb : (off + n) * fb]
                    _write_job_wav(j, seg, _P, n)
                    off += n + gap
                return len(batch)
            except ArbiterError as e:
                msg = str(e).lower()
                if "failed" in msg or "cancelled" in msg or "timed out" in msg:
                    log.warning("breeze batch job died (%s) — resubmitting", e)
                    params = _params(_stage())
                    continue
                log.warning("breeze batch transient (%s) — retrying", e)
                time.sleep(5)
            except (ConnectionError, OSError) as e:
                log.warning("breeze batch connection (%s) — retrying", e)
                time.sleep(5)

    print(
        f"  {len(todo)} breeze lines in {len(batches)} batches "
        f"(≤{BREEZE_BATCH_LINES}/job, window={BREEZE_BATCH_WINDOW})"
    )
    done = 0
    with ThreadPoolExecutor(max_workers=BREEZE_BATCH_WINDOW) as pool:
        futures = [pool.submit(_do_batch, b) for b in batches]
        for fut in as_completed(futures):
            done += fut.result()
            print(f"    {done}/{len(todo)} lines done")

    return [j["output_path"] for j in jobs]


__all__ = [
    "tts_breeze_design_to_file",
    "tts_breeze_many",
    "tts_clone_many",
    "tts_clone_to_file",
    "tts_design_to_file",
    "tts_kokoro_many",
]
