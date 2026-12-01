import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

from src import tts_engine
from src.data_recovery import (
    DataIssue,
    OperationalError,
    RecoveryLedger,
    bounded,
    is_data_error,
)
from src.media_tools import ffmpeg

SAMPLE_RATE = 24000


# ##################################################################
# concat wavs
# concatenate per-line wavs into a single chapter wav at SAMPLE_RATE mono
def concat_wavs(line_paths: list[Path], output_path: Path) -> None:
    if not line_paths:
        raise ValueError("No line files to concatenate")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        for p in line_paths:
            f.write(f"file '{p}'\n")
        list_file = Path(f.name)
    try:
        cmd = [
            ffmpeg(),
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(list_file),
            "-ar",
            str(SAMPLE_RATE),
            "-ac",
            "1",
            str(output_path),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            raise RuntimeError(f"ffmpeg concat failed: {result.stderr}")
    finally:
        list_file.unlink(missing_ok=True)


# ##################################################################
# wav duration
# duration in seconds of a PCM wav file
def wav_duration(path: Path) -> float:
    import wave

    with wave.open(str(path), "rb") as w:
        return w.getnframes() / float(w.getframerate())


# ##################################################################
# write timeline
# per-chapter manifest mapping every spoken line to its absolute start/end
# second within the concatenated chapter wav — the movie storyboard aligns
# scene boundaries to these line times.
def write_timeline(chapter_wav: Path, line_meta: list[dict]) -> Path:
    timeline_path = chapter_wav.with_suffix(".timeline.json")
    entries = []
    cursor = 0.0
    for meta in line_meta:
        dur = wav_duration(meta["path"])
        entries.append(
            {
                "index": meta["index"],
                "speaker": meta["speaker"],
                "text": meta["text"],
                "start": round(cursor, 4),
                "end": round(cursor + dur, 4),
            }
        )
        cursor += dur
    timeline_path.write_text(json.dumps({"chapter": chapter_wav.stem, "lines": entries}, indent=2), encoding="utf-8")
    return timeline_path


# ##################################################################
# synthesize chapter
# synthesize each script line via arbiter tts-clone with character ref WAVs
def split_long_text(text: str, max_words: int = 35) -> list[str]:
    """Split a long line into sentences each <= max_words. qwen3-tts has
    max_new_tokens=2048 and a 600s inference timeout. With 16 concurrent jobs,
    one slow job kills all 16, so we keep each call short (~35 words / ~200
    chars) to keep generation under ~30s."""
    if len(text.split()) <= max_words:
        return [text]
    import re

    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks: list[str] = []
    cur: list[str] = []
    cur_words = 0
    for s in sentences:
        sw = len(s.split())
        if cur_words + sw > max_words and cur:
            chunks.append(" ".join(cur))
            cur = [s]
            cur_words = sw
        else:
            cur.append(s)
            cur_words += sw
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def synthesize_chapter(
    script_path: Path, audio_dir: Path, voices_dir: Path, speaker_set: set[str], ledger: RecoveryLedger | None = None
) -> Path:
    chapter_wav = audio_dir / f"{script_path.stem}.wav"
    # Idempotent: a finished chapter wav is authoritative — never resynthesize
    # or overwrite it. Its timeline was written when it was created.
    if chapter_wav.exists():
        return chapter_wav
    chapter_wav, line_paths, jobs, line_meta = plan_chapter(script_path, audio_dir, voices_dir, speaker_set, ledger)
    if jobs:
        tts_engine.synthesize_jobs(jobs, audio_dir.parent)
    concat_wavs(line_paths, chapter_wav)
    write_timeline(chapter_wav, line_meta)
    return chapter_wav


# ##################################################################
# plan song line
# a song entry becomes one line whose wav comes from the music cache; on a
# cache miss it is generated via music_gen. If generation fails (arbiter down,
# job failure) the lyrics are narrated per line instead and a data issue is
# recorded — nothing is fabricated, and the chapter still completes.
def _plan_song_line(
    *,
    song: dict,
    speaker: str,
    speaker_set: set[str],
    work_dir: Path,
    ledger: RecoveryLedger,
    script_path: Path,
    chapter_name: str,
    line_number: int,
    line_paths: list[Path],
    line_meta: list[dict],
    jobs: list[dict],
    sub_idx: int,
) -> None:
    from src import music_gen

    lyrics = song.get("lyrics", "")
    style = song.get("style", "gentle folk ballad, solo voice")
    title = song.get("title", "Song")
    output_dir = script_path.parent.parent
    sid = song.get("song_id") or music_gen.song_id(style=style, lyrics=lyrics, seed=42001, kind="song")

    wav_path = music_gen.cache_get(output_dir, sid)
    if wav_path is None:
        try:
            target = music_gen.narration_loudness(output_dir)
            wav_path = music_gen.generate(
                output_dir,
                sid=sid,
                style=style,
                lyrics=lyrics,
                seed=42001,
                kind="song",
                title=title,
                target_lufs=target,
            )
        except music_gen.MusicGenerationError as error:
            ledger.record(
                "audio",
                f"{script_path.name}:{line_number}",
                "song_generation_failed",
                f"yue2 song {title!r} could not be generated; narrating lyrics: {error}",
                severity="warning",
                evidence={"song_id": sid, "title": title, "chapter": chapter_name},
                checkpoint={"chapter": chapter_name, "line": line_number},
            )
            wav_path = None

    if wav_path is not None:
        playback_wav = wav_path
        derived_version = music_gen.DERIVED_MUSIC_VERSION
        try:
            playback_wav = music_gen.derive_playback_wav(
                output_dir,
                wav_path,
                sid=sid,
                lyrics=lyrics,
                title=title,
            )
        except music_gen.MusicGenerationError as error:
            raw_duration = wav_duration(wav_path)
            if raw_duration > music_gen.MAX_INSTRUMENTAL_SECONDS + 1e-6:
                ledger.record(
                    "audio",
                    f"{script_path.name}:{line_number}",
                    "song_instrumental_trim_failed",
                    (
                        f"yue2 song {title!r} ({raw_duration:.2f}s) could not be separated/trimmed to "
                        f"<={music_gen.MAX_INSTRUMENTAL_SECONDS:.1f}s instrumental; raw wav kept intact for retry: {error}"
                    ),
                    severity="error",
                    evidence={
                        "song_id": sid,
                        "title": title,
                        "chapter": chapter_name,
                        "raw_wav": str(wav_path),
                        "raw_duration_seconds": round(raw_duration, 4),
                        "max_instrumental_seconds": music_gen.MAX_INSTRUMENTAL_SECONDS,
                        "retryable": True,
                    },
                    checkpoint={"chapter": chapter_name, "line": line_number},
                )
                raise OperationalError(
                    "song_instrumental_trim_failed",
                    f"retryable assembly failure for overlong song {title!r} ({raw_duration:.2f}s): {error}",
                ) from error
            ledger.record(
                "audio",
                f"{script_path.name}:{line_number}",
                "song_instrumental_trim_failed",
                f"yue2 song {title!r} instrumental trim unavailable; keeping short raw song: {error}",
                severity="warning",
                evidence={"song_id": sid, "title": title, "chapter": chapter_name},
                checkpoint={"chapter": chapter_name, "line": line_number},
            )
            playback_wav = wav_path
            derived_version = 0
        playback_sha = _sha256_file(playback_wav)
        line_path = work_dir / f"{sub_idx:05d}.wav"
        if not _song_line_cache_valid(line_path, sid, derived_version, playback_sha):
            line_path.parent.mkdir(parents=True, exist_ok=True)
            line_path.unlink(missing_ok=True)
            line_path.with_suffix(".json").unlink(missing_ok=True)
            try:
                os.link(playback_wav, line_path)
            except OSError:
                import shutil

                shutil.copyfile(playback_wav, line_path)
            _write_song_line_sidecar(line_path, sid, derived_version, playback_sha)
        line_paths.append(line_path)
        line_meta.append(
            {
                "index": sub_idx,
                "speaker": f"{speaker} (song)",
                "text": f"[song: {title}]",
                "path": line_path,
            }
        )
        return

    # narrator recourse: narrate the lyrics per line so the words are still heard.
    narrate_speaker = speaker if speaker in speaker_set else "narrator"
    for piece in split_long_text(lyrics.replace("\n", " ")):
        line_path = work_dir / f"{sub_idx:05d}.wav"
        line_paths.append(line_path)
        line_meta.append({"index": sub_idx, "speaker": narrate_speaker, "text": piece, "path": line_path})
        sub_idx += 1
        if not (line_path.exists() and line_path.stat().st_size >= 100):
            jobs.append({"speaker": narrate_speaker, "text": piece, "output_path": line_path})


# ##################################################################
# plan chapter
# build the list of line paths and per-line jobs for one chapter; nothing
# submitted here, so the caller can group jobs across chapters by speaker
def plan_chapter(
    script_path: Path, audio_dir: Path, voices_dir: Path, speaker_set: set[str], ledger: RecoveryLedger | None = None
) -> tuple[Path, list[Path], list[dict], list[dict]]:
    from src.pronunciation import lexicon_digest, pronounce_text

    # The production lexicon (human-editable pronunciation.json) is applied
    # ONLY to synthesis input; display text and script JSONL keep the author's
    # spelling. Its content digest is bound into every line-WAV cache identity
    # BEFORE the existence shortcut below, so editing a respelling rebuilds
    # exactly the affected audio instead of silently reusing stale wavs.
    project = audio_dir.parent
    lex_digest = lexicon_digest(project)
    chapter_name = script_path.stem
    chapter_wav = audio_dir / f"{chapter_name}.wav"
    frozen_meta_path = script_path.with_name(script_path.name + ".hour.meta.json")
    try:
        frozen_meta = json.loads(frozen_meta_path.read_text(encoding="utf-8")) if frozen_meta_path.is_file() else {}
    except (OSError, ValueError) as error:
        raise OperationalError(
            "frozen_script_meta_unreadable", f"frozen script meta is unreadable: {frozen_meta_path}"
        ) from error
    remapped_lines = set(frozen_meta.get("remapped_line_indexes", []))
    is_remapped_frozen = bool(remapped_lines and frozen_meta.get("legacy_script"))
    work_dir = audio_dir / (f".lines_{chapter_name}.frozen" if is_remapped_frozen else f".lines_{chapter_name}")
    legacy_work_dir = audio_dir / f".lines_{chapter_name}"
    work_dir.mkdir(parents=True, exist_ok=True)
    line_paths: list[Path] = []
    line_meta: list[dict] = []
    jobs: list[dict] = []
    sub_idx = 0
    raw_index = 0
    ledger = ledger or RecoveryLedger(audio_dir.parent)

    def quarantine(line_number: int, code: str, message: str, raw: str) -> None:
        ledger.record(
            "audio",
            f"{script_path.name}:{line_number}",
            code,
            message,
            severity="quarantine",
            evidence={"script": script_path.name, "line": line_number, "raw": bounded(raw)},
            checkpoint={"chapter": chapter_name, "valid_lines_before": raw_index},
        )

    with open(script_path, "r", encoding="utf-8") as f:
        for line_number, raw in enumerate(f, 1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                entry = json.loads(raw)
            except ValueError:
                quarantine(line_number, "script_line_unparseable", "script line is not valid JSON; skipped", raw)
                continue
            if not isinstance(entry, dict) or len(entry) != 1:
                quarantine(
                    line_number,
                    "script_line_malformed",
                    "script line is not a single speaker->text object; skipped",
                    raw,
                )
                continue
            speaker = next(iter(entry.keys()))
            value = entry[speaker]
            if isinstance(value, dict) and "song" in value:
                _plan_song_line(
                    song=value["song"],
                    speaker=speaker,
                    speaker_set=speaker_set,
                    work_dir=work_dir,
                    ledger=ledger,
                    script_path=script_path,
                    chapter_name=chapter_name,
                    line_number=line_number,
                    line_paths=line_paths,
                    line_meta=line_meta,
                    jobs=jobs,
                    sub_idx=sub_idx,
                )
                sub_idx = len(line_paths)
                raw_index += 1
                continue
            text = value
            if not isinstance(text, str) or not text.strip():
                quarantine(
                    line_number, "script_line_text_unusable", "script line text is empty or not text; skipped", raw
                )
                continue
            if speaker not in speaker_set:
                # Pending: never rewritten to narrator (that would silently skip an actor); other lines still synthesize.
                quarantine(
                    line_number,
                    "script_speaker_unknown",
                    f"speaker {speaker!r} not in voices; line left pending, not voiced",
                    raw,
                )
                continue
            for piece in split_long_text(text):
                line_path = work_dir / f"{sub_idx:05d}.wav"
                synthesis_text = pronounce_text(piece, project) if lex_digest else piece
                if lex_digest and not _line_cache_valid(line_path, piece, synthesis_text, speaker, lex_digest):
                    # stale or unbound line wav: remove it AND any old sidecar so
                    # the re-synthesized audio is rebound only after it exists.
                    line_path.unlink(missing_ok=True)
                    line_path.with_suffix(".json").unlink(missing_ok=True)
                legacy_path = legacy_work_dir / f"{sub_idx:05d}.wav"
                if (
                    is_remapped_frozen
                    and raw_index not in remapped_lines
                    and legacy_path.is_file()
                    and not line_path.exists()
                ):
                    os.link(legacy_path, line_path)
                line_paths.append(line_path)
                line_meta.append({"index": sub_idx, "speaker": speaker, "text": piece, "path": line_path})
                sub_idx += 1
                if not (line_path.exists() and line_path.stat().st_size >= 100):
                    jobs.append(
                        {
                            "speaker": speaker,
                            "text": synthesis_text,
                            "output_path": line_path,
                            # display binding for the post-synthesis sidecar
                            "display_text": piece,
                            "lexicon_digest": lex_digest,
                        }
                    )
            raw_index += 1
    if not line_paths:
        raise DataIssue(
            "script_no_usable_lines", f"script has no usable lines: {script_path.name}", {"script": script_path.name}
        )
    return chapter_wav, line_paths, jobs, line_meta


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _song_line_cache_valid(line_path: Path, sid: str, derived_version: int, playback_sha: str) -> bool:
    if not (line_path.is_file() and line_path.stat().st_size >= 100):
        return False
    sidecar = line_path.with_suffix(".json")
    try:
        bound = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return (
        isinstance(bound, dict)
        and bound.get("song_id") == sid
        and bound.get("derived_version") == derived_version
        and bound.get("derived_sha256") == playback_sha
        and _sha256_file(line_path) == playback_sha
    )


def _write_song_line_sidecar(line_path: Path, sid: str, derived_version: int, playback_sha: str) -> None:
    sidecar = line_path.with_suffix(".json")
    partial = sidecar.with_suffix(".json.partial")
    partial.write_text(
        json.dumps(
            {
                "song_id": sid,
                "derived_version": derived_version,
                "derived_sha256": playback_sha,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    partial.replace(sidecar)


# ##################################################################
# line cache identity
# With a lexicon present, a line wav is only a cache hit when its sidecar
# binds the exact synthesis inputs: original text, respelled text, speaker and
# the lexicon content digest. Any edit to a respelling (or the text/speaker)
# invalidates the cached wav before it can be reused; the job then re-synthesizes
# and the sidecar is rewritten with the new identity.
def _line_cache_valid(line_path: Path, display_text: str, synthesis_text: str, speaker: str, lex_digest: str) -> bool:
    if not (line_path.exists() and line_path.stat().st_size >= 100):
        return False
    sidecar = line_path.with_suffix(".json")
    try:
        bound = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return (
        bound.get("display_text") == display_text
        and bound.get("synthesis_text") == synthesis_text
        and bound.get("speaker") == speaker
        and bound.get("lexicon_digest") == lex_digest
    )


def write_line_wav(line_path: Path, frames: bytes, params, job: dict | None = None) -> None:
    """Write one synthesized line wav atomically (temp + rename) and, for a
    lexicon-bound job, immediately bind its provenance sidecar — the single
    write boundary every TTS engine funnels through, so a completed line is
    resumable the instant its bytes land, whatever happens to the rest of
    the batch. A payload that is not a whole number of frames is a truncated
    engine response: refuse it before any bytes or sidecar land."""
    import wave as _wave

    frame_bytes = params.sampwidth * params.nchannels
    if not frames or len(frames) % frame_bytes:
        raise ValueError(
            f"truncated wav payload for {line_path.name}: {len(frames)} bytes is not a whole number of {frame_bytes}-byte frames"
        )
    line_path.parent.mkdir(parents=True, exist_ok=True)
    partial = line_path.with_suffix(".wav.partial")
    with _wave.open(str(partial), "wb") as w:
        w.setnchannels(params.nchannels)
        w.setsampwidth(params.sampwidth)
        w.setframerate(params.framerate)
        w.writeframes(frames)
    partial.replace(line_path)
    if job is not None and job.get("lexicon_digest"):
        _write_line_sidecar(line_path, job["display_text"], job["text"], job["speaker"], job["lexicon_digest"])


def _write_line_sidecar(line_path: Path, display_text: str, synthesis_text: str, speaker: str, lex_digest: str) -> None:
    sidecar = line_path.with_suffix(".json")
    partial = sidecar.with_suffix(".json.partial")
    partial.write_text(
        json.dumps(
            {
                "display_text": display_text,
                "synthesis_text": synthesis_text,
                "speaker": speaker,
                "lexicon_digest": lex_digest,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    partial.replace(sidecar)


# ##################################################################
# synthesize all chapters
# plan all jobs, then hand them to the selected TTS engine — which binds each
# finished wav's provenance sidecar the moment its bytes land, so an
# interrupted run leaves completed lines as valid cache hits for resume —
# then assemble each chapter wav in original order
def synthesize_all_chapters(output_dir: Path, max_chapters: int = 0) -> list[Path]:
    from src.voice_assets import require_audio_binding

    require_audio_binding(output_dir, output_dir / "audio", tts_engine.engine_name())
    script_dir = output_dir / "script"
    audio_dir = output_dir / "audio"
    voices_dir = output_dir / "voices"
    if not script_dir.exists():
        raise OperationalError("script_dir_missing", "script directory not found")
    if not tts_engine.voices_ready(output_dir):
        raise OperationalError("voices_not_ready", "character voices not prepared — run the voices step first")
    speaker_set = tts_engine.speaker_set(output_dir)
    audio_dir.mkdir(parents=True, exist_ok=True)
    ledger = RecoveryLedger(output_dir)
    script_files = sorted(script_dir.glob("*.jsonl"))
    if max_chapters > 0:
        script_files = script_files[:max_chapters]

    # Phase 1: plan every chapter without submitting anything. Chapters whose
    # wav AND timeline already exist are fully done — skip them entirely.
    plans: list[tuple[Path, Path, list[Path], list[dict]]] = []  # (script, chapter_wav, line_paths, line_meta)
    all_jobs: list[dict] = []
    created: list[Path] = []
    for script_path in script_files:
        chapter_wav = audio_dir / f"{script_path.stem}.wav"
        if chapter_wav.exists() and chapter_wav.with_suffix(".timeline.json").exists():
            created.append(chapter_wav)
            continue
        try:
            chapter_wav, line_paths, jobs, line_meta = plan_chapter(
                script_path, audio_dir, voices_dir, speaker_set, ledger
            )
        except Exception as error:
            if not is_data_error(error):
                raise
            ledger.record_error("audio", script_path.name, error, checkpoint={"chapter": script_path.stem})
            continue
        plans.append((script_path, chapter_wav, line_paths, line_meta))
        all_jobs.extend(jobs)

    # Phase 2: hand every pending line job to the selected TTS engine. Each
    # lexicon-bound job carries its own provenance (display_text, text,
    # speaker, lexicon_digest) and the engine binds its sidecar AT THE WRITE
    # BOUNDARY, the moment its wav bytes land — so a batch failure or
    # interruption after thousands of lines can never strand finished wavs
    # unbound (resume would delete them as untrusted). No post-hoc rebinding
    # happens here: a wav that reached disk without its sidecar is of unknown
    # origin and is re-synthesized, never blessed after the fact.
    if all_jobs:
        tts_engine.synthesize_jobs(all_jobs, output_dir)

    # Phase 3: concatenate each chapter from its (now complete) line wavs and
    # write the per-line timing manifest the movie storyboard aligns to.
    for script_path, chapter_wav, line_paths, line_meta in plans:
        if not chapter_wav.exists():
            concat_wavs(line_paths, chapter_wav)
        if not chapter_wav.with_suffix(".timeline.json").exists():
            write_timeline(chapter_wav, line_meta)
        created.append(chapter_wav)
    return created
