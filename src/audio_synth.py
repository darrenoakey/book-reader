import hashlib
import json
import os
import re
import subprocess
import tempfile
from collections.abc import Iterable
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
from src.pronunciation import (
    MATCH_VERSION,
    PREVIOUS_MATCH_VERSION,
    PREVIOUS_RENDER_VERSION,
    RENDER_VERSION,
    Pronunciation,
    normalize_uppercase_runs,
    resolve_pronunciation,
)
from src.render_headroom import require_render_headroom

SAMPLE_RATE = 24000
PROTECTED_NARRATION_VERSION = 1
_SENTENCE_GAP = re.compile(r"(?<=[.!?])\s+")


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
def write_timeline(
    chapter_wav: Path, line_meta: list[dict], lex_digest: str | None = None, spoken: str | None = None
) -> Path:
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
    document = {"chapter": chapter_wav.stem, "lines": entries}
    if lex_digest is not None:
        document["lexicon_digest"] = lex_digest
        document["raw_audio_sha256"] = _sha256_file(chapter_wav)
        if spoken is not None:
            document["spoken_lexicon_sha256"] = spoken
    if any(meta.get("protected_narration") for meta in line_meta):
        document["protected_narration_version"] = PROTECTED_NARRATION_VERSION
    if any(meta.get("speech_normalized") for meta in line_meta):
        document["speech_render_version"] = RENDER_VERSION
        document["speech_payload_sha256"] = _speech_payload_sha256(
            (meta["speaker"], meta["text"], meta["synthesis_text"])
            for meta in line_meta if "synthesis_text" in meta
        )
    partial = timeline_path.with_suffix(".json.partial")
    partial.write_text(json.dumps(document, indent=2), encoding="utf-8")
    partial.replace(timeline_path)
    return timeline_path


# ##################################################################
# synthesize chapter
# synthesize each script line via arbiter tts-clone with character ref WAVs
def split_long_text(
    text: str, max_words: int = 35, *, protected: Iterable[tuple[int, int, str]] = (),
) -> list[str]:
    """Batch sentences around a soft word limit without cutting source matches."""
    if len(text.split()) <= max_words:
        return [text]
    spans = iter(protected)
    span = next(spans, None)
    sentences = []
    cursor = 0
    for gap in _SENTENCE_GAP.finditer(text):
        while span is not None and span[1] <= gap.start():
            span = next(spans, None)
        if span is not None and span[0] < gap.end():
            continue
        sentences.append(text[cursor:gap.start()])
        cursor = gap.end()
    sentences.append(text[cursor:])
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



def _narration_pieces(text: str, pronunciation: Pronunciation) -> list[str]:
    return split_long_text(text, protected=pronunciation.replacements(text))


def _legacy_narration_current(script: Path, timeline: dict, pronunciation: Pronunciation) -> bool:
    """Migrate only chapters that can contain a cut name or unbound spoken lyrics."""
    if timeline.get("protected_narration_version") == PROTECTED_NARRATION_VERSION:
        return True
    songs = 0
    with script.open(encoding="utf-8") as handle:
        for raw in handle:
            try:
                entry = json.loads(raw)
            except ValueError:
                continue  # Same quarantine as plan_chapter.
            if not isinstance(entry, dict) or len(entry) != 1:
                continue
            value = next(iter(entry.values()))
            if isinstance(value, dict) and "song" in value:
                songs += 1
            elif (pronunciation.digest or pronunciation.fragmented_pattern) and isinstance(value, str):
                legacy = split_long_text(value)
                if len(legacy) > 1 and legacy != _narration_pieces(value, pronunciation):
                    return False
    if not songs:
        return True
    lines = timeline.get("lines")
    return isinstance(lines, list) and songs == sum(
        isinstance(line, dict)
        and str(line.get("speaker", "")).endswith(" (song)")
        and str(line.get("text", "")).startswith("[song: ")
        for line in lines
    )


# ##################################################################
# spoken lexicon fingerprint
# the replacements this chapter's script actually speaks, in order. Entries it
# never speaks are absent, so correcting one name leaves every other chapter's
# fingerprint alone. None when a chapter holds a song: its narration fallback
# splits lyrics separately, so that chapter is simply rebuilt from cached lines.
def spoken_lexicon(
    script: Path, pronunciation: Pronunciation, *, render_version: str = RENDER_VERSION,
) -> str | None:
    previous = render_version == PREVIOUS_RENDER_VERSION
    match_version = PREVIOUS_MATCH_VERSION if previous else MATCH_VERSION
    digest = hashlib.sha256(f"{match_version}\0{render_version}\0".encode())
    with script.open(encoding="utf-8") as handle:
        for raw in handle:
            try:
                entry = json.loads(raw)
            except ValueError:
                continue  # Same quarantine as plan_chapter.
            for text in entry.values() if isinstance(entry, dict) else ():
                if isinstance(text, dict):
                    return None
                if isinstance(text, str):
                    used = [[text[start:end], said] for start, end, said in pronunciation.replacements(text)]
                    substituted = pronunciation.substituted(text)
                    normalized = normalize_uppercase_runs(substituted)
                    if previous:
                        # Old fingerprint could not attest global case repair.
                        # Compare old replacement layout ONLY when current
                        # final whole speech equals that substitution.
                        if normalized != substituted:
                            return None
                        digest.update(json.dumps(used).encode())
                    else:
                        digest.update(json.dumps([used, normalized if normalized != substituted else None]).encode())
    return digest.hexdigest()


def _speech_payload_sha256(rows: Iterable[tuple[str, str, str]]) -> str:
    digest = hashlib.sha256(f"{MATCH_VERSION}\0{RENDER_VERSION}\0".encode())
    for row in rows:
        digest.update(json.dumps(row, ensure_ascii=False).encode())
        digest.update(b"\n")
    return digest.hexdigest()


def _global_speech_current(script: Path, timeline: dict, pronunciation: Pronunciation) -> bool:
    if pronunciation.digest:
        return True  # versioned effective digest already enforced
    changed = False
    with script.open(encoding="utf-8") as handle:
        for raw in handle:
            try:
                entry = json.loads(raw)
            except ValueError:
                continue
            if isinstance(entry, dict) and len(entry) == 1:
                value = next(iter(entry.values()))
                if isinstance(value, str) and pronunciation.render(value) != value:
                    changed = True
    rows = []
    lines = timeline.get("lines", ())
    if isinstance(lines, list):
        for line in lines:
            if not isinstance(line, dict):
                continue
            speaker, text = line.get("speaker"), line.get("text")
            # Actual sung assets are not TTS; only narration fallback.
            if isinstance(speaker, str) and isinstance(text, str) and not speaker.endswith(" (song)"):
                rendered = pronunciation.render(text)
                changed |= rendered != text
                rows.append((speaker, text, rendered))
    if timeline.get("speech_render_version") is not None:
        # Existing bound speech can become stale even if a cast-only name
        # is removed and its new render is now unchanged.
        return timeline.get("speech_render_version") == RENDER_VERSION and (
            timeline.get("speech_payload_sha256") == _speech_payload_sha256(rows)
        )
    return not changed


def _carry_unaffected_chapter(chapter_wav: Path, script: Path, pronunciation: Pronunciation) -> None:
    """Re-stamp a finished chapter whose spoken entries did not change; its audio is untouched."""
    timeline = chapter_wav.with_suffix(".timeline.json")
    if not pronunciation.digest or not chapter_wav.is_file() or chapter_wav.with_suffix(".timeline.pending").exists():
        return
    try:
        bound = json.loads(timeline.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if not isinstance(bound, dict) or bound.get("lexicon_digest", "") in ("", pronunciation.digest):
        return
    spoken = bound.get("spoken_lexicon_sha256")
    current = spoken_lexicon(script, pronunciation)
    if not spoken or current is None:
        return
    # Check current replacement inputs against the exact prior layout,
    # NOT an old reconstruction of speech. Global case changes return
    # no compatibility fingerprint, so they cannot be silently carried.
    if spoken != current and spoken != spoken_lexicon(script, pronunciation, render_version=PREVIOUS_RENDER_VERSION):
        return
    partial = timeline.with_suffix(".json.partial")
    partial.write_text(json.dumps({
        **bound, "lexicon_digest": pronunciation.digest, "spoken_lexicon_sha256": current,
    }, indent=2), encoding="utf-8")
    partial.replace(timeline)


def synthesize_chapter(
    script_path: Path, audio_dir: Path, voices_dir: Path, speaker_set: set[str], ledger: RecoveryLedger | None = None
) -> Path:
    require_render_headroom(audio_dir.parent, [script_path])
    pronunciation = resolve_pronunciation(audio_dir.parent)
    chapter_wav = audio_dir / f"{script_path.stem}.wav"
    _carry_unaffected_chapter(chapter_wav, script_path, pronunciation)
    if _chapter_cache_current(chapter_wav, pronunciation.digest, allow_missing_timeline=True,
                              script=script_path, pronunciation=pronunciation):
        return chapter_wav
    chapter_wav, line_paths, jobs, line_meta = plan_chapter(
        script_path, audio_dir, voices_dir, speaker_set, ledger, pronunciation=pronunciation
    )
    _synthesize_pending(jobs, audio_dir.parent)
    _publish_chapter(
        chapter_wav, line_paths, line_meta, pronunciation.digest, spoken_lexicon(script_path, pronunciation)
    )
    return chapter_wav


def _chapter_cache_current(
    chapter_wav: Path, digest: str, *, allow_missing_timeline: bool = False,
    script: Path | None = None, pronunciation: Pronunciation | None = None,
) -> bool:
    if not chapter_wav.is_file() or chapter_wav.with_suffix(".timeline.pending").exists():
        return False
    try:
        bound = json.loads(chapter_wav.with_suffix(".timeline.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        if not allow_missing_timeline or digest:
            return False
        bound = {}
    except (OSError, ValueError):
        return False
    return (
        isinstance(bound, dict) and bound.get("lexicon_digest", "") == digest
        and (script is None or pronunciation is None or (
            _legacy_narration_current(script, bound, pronunciation)
            and _global_speech_current(script, bound, pronunciation)
        ))
    )


def _publish_chapter(
    chapter_wav: Path, lines: list[Path], line_meta: list[dict], digest: str, spoken: str | None = None
) -> None:
    # Keep the previous WAV until ffmpeg has succeeded. The marker makes an
    # interruption between the two file replacements an untrusted cache hit.
    pending = chapter_wav.with_suffix(".timeline.pending")
    timeline = chapter_wav.with_suffix(".timeline.json")
    protected = any(meta.get("protected_narration") for meta in line_meta)
    normalized = any(meta.get("speech_normalized") for meta in line_meta)
    if not (digest or protected or normalized) and chapter_wav.is_file() and not (timeline.exists() or pending.exists()):
        # Same legacy behavior: recover timings without replacing finished audio.
        write_timeline(chapter_wav, line_meta)
        return
    bound = bool(digest or protected or normalized or pending.exists())
    if not bound and timeline.is_file():
        # A stale receipt can also be caused by removing the last lexicon.
        bound = not _chapter_cache_current(chapter_wav, digest)
    with tempfile.TemporaryDirectory(dir=chapter_wav.parent) as temp:
        partial = Path(temp) / chapter_wav.name
        concat_wavs(lines, partial)
        pending.touch()
        partial.replace(chapter_wav)
        write_timeline(chapter_wav, line_meta, digest if bound else None, spoken)
        pending.unlink()


def pronunciation_cache_current(
    output_dir: Path, digest: str | None = None, max_chapters: int = 0,
    *, pronunciation: Pronunciation | None = None,
) -> bool:
    """Check pronunciation before honoring the pipeline's completed-audio marker."""
    pronunciation = pronunciation or resolve_pronunciation(output_dir)
    if digest is None:
        digest = pronunciation.digest
    audio_dir = output_dir / "audio"
    scripts = sorted((output_dir / "script").glob("*.jsonl"))
    if max_chapters > 0:
        scripts = scripts[:max_chapters]
    chapters = [audio_dir / f"{script.stem}.wav" for script in scripts]
    if digest:
        return bool(chapters) and all(
            _chapter_cache_current(chapter, digest, script=script, pronunciation=pronunciation)
            for chapter, script in zip(chapters, scripts, strict=True)
        )
    # Keep the lexicon-free legacy shortcut, except for existing bound or
    # interrupted chapters. Check only the selected export when limited.
    if max_chapters > 0 and chapters:
        timelines = [chapter.with_suffix(".timeline.json") for chapter in chapters]
        markers = [chapter.with_suffix(".timeline.pending") for chapter in chapters]
    else:
        timelines = list(audio_dir.glob("*.timeline.json"))
        markers = list(audio_dir.glob("*.timeline.pending"))
    for timeline in timelines:
        try:
            document = json.loads(timeline.read_text(encoding="utf-8"))
        except FileNotFoundError:
            continue
        except (OSError, ValueError):
            return False
        if not isinstance(document, dict) or document.get("lexicon_digest"):
            return False
    return not any(marker.exists() for marker in markers) and all(
        not chapter.is_file() or _chapter_cache_current(
            chapter, digest, allow_missing_timeline=True, script=script, pronunciation=pronunciation,
        )
        for chapter, script in zip(chapters, scripts, strict=True)
    )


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
    pronunciation: Pronunciation,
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
                "protected_narration": True,
                "path": line_path,
            }
        )
        return

    # narrator recourse: narrate the lyrics per line so the words are still heard.
    narrate_speaker = speaker if speaker in speaker_set else "narrator"
    _plan_song_fallback(
        lyrics, sid, narrate_speaker, work_dir, line_paths, line_meta, jobs, sub_idx, pronunciation,
    )


def _plan_song_fallback(
    lyrics: str, song_id: str, speaker: str, work_dir: Path, line_paths: list[Path],
    line_meta: list[dict], jobs: list[dict], sub_idx: int, pronunciation: Pronunciation,
) -> None:
    for piece in _narration_pieces(lyrics, pronunciation):
        line_path = work_dir / f"{sub_idx:05d}.wav"
        line_paths.append(line_path)
        rendered = pronunciation.render(piece)
        line_meta.append({
            "index": sub_idx, "speaker": speaker, "text": piece, "path": line_path,
            "protected_narration": True,
            "speech_normalized": rendered != piece, "synthesis_text": rendered,
        })
        sub_idx += 1
        job = {
            "speaker": speaker,
            "text": rendered,
            "output_path": line_path,
            "display_text": piece,
            "lexicon_digest": pronunciation.digest,
            "narrated_song_id": song_id,
        }
        if not line_job_cached(job):
            jobs.append(job)


# ##################################################################
# plan chapter
# build the list of line paths and per-line jobs for one chapter; nothing
# submitted here, so the caller can group jobs across chapters by speaker
def plan_chapter(
    script_path: Path, audio_dir: Path, voices_dir: Path, speaker_set: set[str], ledger: RecoveryLedger | None = None,
    *, pronunciation: Pronunciation | None = None,
) -> tuple[Path, list[Path], list[dict], list[dict]]:
    # Bind text and cache identity to the same validated series snapshot.
    pronunciation = pronunciation or resolve_pronunciation(audio_dir.parent)
    lex_digest = pronunciation.digest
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
    after_song = False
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
                    pronunciation=pronunciation,
                )
                sub_idx = len(line_paths)
                after_song = True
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
            pieces = _narration_pieces(text, pronunciation)
            protected = pieces != split_long_text(text)
            for piece in pieces:
                line_path = work_dir / f"{sub_idx:05d}.wav"
                rendered = pronunciation.render(piece)
                job = {
                    "speaker": speaker,
                    "text": rendered,
                    "output_path": line_path,
                    "display_text": piece,
                    "lexicon_digest": lex_digest,
                }
                if rendered != piece and not lex_digest:
                    job["require_provenance"] = True
                if after_song:
                    # A sung asset and its narration fallback can take different
                    # numbers of slots. Never accept position-only hits after it.
                    job["require_provenance"] = True
                cached = line_job_cached(job)
                legacy_path = legacy_work_dir / f"{sub_idx:05d}.wav"
                if (
                    not cached
                    and is_remapped_frozen
                    and raw_index not in remapped_lines
                    and not line_path.exists()
                    and line_job_cached({**job, "output_path": legacy_path})
                ):
                    legacy_sidecar = legacy_path.with_suffix(".json")
                    sidecar = line_path.with_suffix(".json")
                    if legacy_sidecar.is_file() and not sidecar.exists():
                        os.link(legacy_sidecar, sidecar)
                    os.link(legacy_path, line_path)
                    cached = line_job_cached(job)
                line_paths.append(line_path)
                meta = {"index": sub_idx, "speaker": speaker, "text": piece, "path": line_path,
                        "synthesis_text": rendered}
                if protected:
                    meta["protected_narration"] = True
                if rendered != piece:
                    meta["speech_normalized"] = True
                line_meta.append(meta)
                sub_idx += 1
                if not cached:
                    jobs.append(job)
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
# binds the exact synthesis inputs: original text, respelled text and speaker.
# The respelled text is the only way a lexicon reaches the engine, so editing a
# respelling invalidates exactly the lines that speak it. The whole-lexicon
# digest is recorded for provenance but is NOT compared: comparing it once threw
# away all 9,409 unchanged lines of a finished book (25 hours of synthesis) when
# only the digest's own layout changed.
def line_job_cached(job: dict) -> bool:
    line_path = job["output_path"]
    lex_digest = job.get("lexicon_digest", "")
    if not (line_path.exists() and line_path.stat().st_size >= 100):
        return False
    sidecar = line_path.with_suffix(".json")
    song_fallback = "narrated_song_id" in job
    if not (lex_digest or song_fallback or job.get("require_provenance")) and (
        "display_text" not in job or not sidecar.exists()
    ):
        return True
    try:
        bound = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return (
        isinstance(bound, dict)
        and "display_text" in job
        and bound.get("display_text") == job["display_text"]
        and bound.get("synthesis_text") == job["text"]
        and bound.get("speaker") == job["speaker"]
        and bound.get("narrated_song_id") == job.get("narrated_song_id")
        and (not song_fallback or bound.get("wav_sha256") == _sha256_file(line_path))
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
    digest = job.get("lexicon_digest", "") if job is not None else ""
    bound = job is not None and "display_text" in job and (
        digest or "narrated_song_id" in job or job.get("require_provenance") or line_path.with_suffix(".json").exists()
    )
    if bound:
        # Revoke the old binding only after validating and writing the new
        # PCM; never unlink stale audio or trust it during an interrupted swap.
        _write_line_sidecar(line_path, {})
    partial.replace(line_path)
    if bound:
        identity = {
            "display_text": job["display_text"], "synthesis_text": job["text"],
            "speaker": job["speaker"], "lexicon_digest": digest,
        }
        if "narrated_song_id" in job:
            identity["narrated_song_id"] = job["narrated_song_id"]
            identity["wav_sha256"] = _sha256_file(line_path)
        _write_line_sidecar(line_path, identity)


def _write_line_sidecar(line_path: Path, document: dict) -> None:
    sidecar = line_path.with_suffix(".json")
    partial = sidecar.with_suffix(".json.partial")
    partial.write_text(json.dumps(document, indent=2, ensure_ascii=False), encoding="utf-8")
    partial.replace(sidecar)


# ##################################################################
# synthesize all chapters
# plan all jobs, then hand them to the selected TTS engine — which binds each
# finished wav's provenance sidecar the moment its bytes land, so an
# interrupted run leaves completed lines as valid cache hits for resume —
# then assemble each chapter wav in original order
def _synthesize_pending(jobs: list[dict], output_dir: Path) -> None:
    if jobs:
        tts_engine.synthesize_jobs(jobs, output_dir)
    for job in jobs:
        if not line_job_cached(job):
            raise OperationalError("unbound_line_audio", f"untrusted synthesized line: {job['output_path']}")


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

    # Phase 1: plan without submitting, using one pronunciation snapshot for
    # both cache checks and synthesis text throughout this run.
    pronunciation = resolve_pronunciation(output_dir)
    plans: list[tuple[Path, Path, list[Path], list[dict]]] = []  # (script, chapter_wav, line_paths, line_meta)
    all_jobs: list[dict] = []
    created: list[Path] = []
    for script_path in script_files:
        chapter_wav = audio_dir / f"{script_path.stem}.wav"
        _carry_unaffected_chapter(chapter_wav, script_path, pronunciation)
        if _chapter_cache_current(chapter_wav, pronunciation.digest, script=script_path, pronunciation=pronunciation):
            created.append(chapter_wav)
            continue
        # Between chapters: re-measure live free space so a render stops
        # safely at a chapter boundary if another writer consumed the volume.
        require_render_headroom(output_dir, [script_path])
        try:
            chapter_wav, line_paths, jobs, line_meta = plan_chapter(
                script_path, audio_dir, voices_dir, speaker_set, ledger, pronunciation=pronunciation
            )
        except Exception as error:
            if not is_data_error(error):
                raise
            ledger.record_error("audio", script_path.name, error, checkpoint={"chapter": script_path.stem})
            if chapter_wav.exists():
                raise OperationalError("stale_chapter_audio", f"cannot refresh stale chapter audio: {chapter_wav}") from error
            continue
        plans.append((script_path, chapter_wav, line_paths, line_meta))
        all_jobs.extend(jobs)

    # Before the first line is written (and on every resume, which plans
    # only the unfinished chapters): the volume must be healthy and hold
    # measured headroom for everything still to be written.
    require_render_headroom(output_dir, [script_path for script_path, *_ in plans])

    # Phase 2: hand every pending line job to the selected TTS engine. Each
    # lexicon-bound job carries its own provenance (display_text, text,
    # speaker, lexicon_digest) and the engine binds its sidecar AT THE WRITE
    # BOUNDARY, the moment its wav bytes land — so a batch failure or
    # interruption after thousands of lines can never strand finished wavs
    # unbound (resume would treat them as untrusted). No post-hoc rebinding
    # happens here: a wav that reached disk without its sidecar is of unknown
    # origin and is re-synthesized, never blessed after the fact.
    _synthesize_pending(all_jobs, output_dir)

    # Phase 3: concatenate each chapter from its (now complete) line wavs and
    # write the per-line timing manifest the movie storyboard aligns to.
    for script_path, chapter_wav, line_paths, line_meta in plans:
        require_render_headroom(output_dir, [script_path])
        _publish_chapter(
            chapter_wav, line_paths, line_meta, pronunciation.digest, spoken_lexicon(script_path, pronunciation)
        )
        created.append(chapter_wav)
    return created
