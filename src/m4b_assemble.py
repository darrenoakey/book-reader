import hashlib
import json
import math
import re
import subprocess
import tempfile
from pathlib import Path

from src import tts_engine
from src.media_tools import ffmpeg, ffprobe

PAUSE_BETWEEN_CHAPTERS_SEC = 3.0
PAUSE_AFTER_CHIME_SEC = 0.5
PAUSE_AFTER_ANNOUNCEMENT_SEC = 1.0
SAMPLE_RATE = 24000
AUDIOBOOK_ASSEMBLY_NAME = "audiobook_assembly.json"

# instrumental yue2 style prompts for the once-per-book music assets.
INTRO_BED_STYLE = (
    "instrumental Pernese folk harp interlude, gentle, warm, no vocals, "
    "calm, ~70 bpm, intimate acoustic"
)
STINGER_STYLE = (
    "short instrumental Pernese folk harp motif, bright, no vocals, "
    "a single clear flourish"
)
INTRO_BED_SEED = 42010
STINGER_SEED = 42011
# music assets (yue2) are opt-in so unit tests and non-music runs never touch
# the GPU; the pipeline's m4b step enables them explicitly.
GENERATE_MUSIC_ASSETS = False


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _wav_info(path: Path) -> tuple[int, int]:
    probe = subprocess.run(
        [ffprobe(), "-v", "error", "-select_streams", "a:0", "-show_entries",
         "stream=sample_rate,duration_ts,time_base:format=format_name", "-of", "json", str(path)],
        capture_output=True, text=True, check=False, timeout=120,
    )
    try:
        data = json.loads(probe.stdout)
        stream = data["streams"][0]
        rate = int(stream["sample_rate"])
        numerator, denominator = map(int, stream["time_base"].split("/"))
        frames = round(int(stream["duration_ts"]) * numerator * rate / denominator)
        if probe.returncode or data["format"]["format_name"] != "wav" or rate <= 0 or frames <= 0:
            raise ValueError
    except (ValueError, KeyError, IndexError, TypeError, ZeroDivisionError) as error:
        raise ValueError(f"Invalid or empty WAV: {path}") from error
    decoded = subprocess.run(
        [ffmpeg(), "-v", "error", "-xerror", "-i", str(path), "-progress", "pipe:1", "-f", "null", "-"],
        capture_output=True, text=True, check=False, timeout=300,
    )
    durations = re.findall(r"^out_time_us=(\d+)$", decoded.stdout, re.MULTILINE)
    if decoded.returncode or not durations or int(durations[-1]) <= 0:
        raise ValueError(f"Undecodable or empty WAV: {path}")
    return rate, frames


def _authored_assets(output_dir: Path) -> dict[str, Path] | None:
    manifest = output_dir / "music_assets.json"
    if not manifest.exists() and not manifest.is_symlink():
        return None
    try:
        if not manifest.resolve().is_relative_to(output_dir.resolve()):
            raise ValueError("manifest escapes project")
        data = json.loads(manifest.read_text())
        if not isinstance(data, dict) or type(data.get("version")) is not int or data["version"] != 1:
            raise ValueError("invalid version")
        root = output_dir.resolve()
        assets = {}
        for name in ("intro_bed", "chapter_marker"):
            record = data[name]
            path = record["path"]
            expected = record["sha256"]
            if not isinstance(path, str) or not path or Path(path).is_absolute():
                raise ValueError(f"invalid {name} path")
            if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
                raise ValueError(f"invalid {name} hash")
            asset = (root / path).resolve()
            if not asset.is_relative_to(root) or not asset.is_file():
                raise ValueError(f"missing or escaped {name}")
            if _sha256(asset) != expected:
                raise ValueError(f"{name} hash mismatch")
            _wav_info(asset)
            assets[name] = asset
        return assets
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid music_assets.json: {error}") from error


def _authored_cache_inputs(
    output_dir: Path, title: str, author: str, max_chapters: int,
    cover_path: Path | None, require_generated_cover: bool,
) -> dict:
    audio_dir = output_dir / "audio"
    receipt = output_dir / "intro_bed_receipt.json"
    return {
        "version": 1,
        "title": title,
        "author": author,
        "max_chapters": max_chapters,
        "require_generated_cover": require_generated_cover,
        "cover": [cover_path.name, _sha256(cover_path)] if cover_path else None,
        "music_manifest_sha256": _sha256(output_dir / "music_assets.json"),
        "intro_receipt_sha256": _sha256(receipt) if receipt.is_file() else None,
        "audio": {p.name: _sha256(p) for p in sorted(audio_dir.glob("*.wav")) if p.is_file()},
    }


# ##################################################################
# number duplicate titles
# append numbers to titles that appear more than once
def number_duplicate_titles(chapters: list[dict]) -> None:
    from collections import Counter

    counts = Counter(ch["title"] for ch in chapters)
    duplicates = {title for title, count in counts.items() if count > 1}
    seen: dict[str, int] = {}
    for ch in chapters:
        title = ch["title"]
        if title in duplicates:
            seen[title] = seen.get(title, 0) + 1
            ch["title"] = f"{title} {seen[title]}"


# ##################################################################
# find cover image
# look for cover image in output directory; a generated audiobook cover
# (audiobook_cover.jpg) always wins over the source EPUB's own cover file
def find_cover_image(output_dir: Path) -> Path | None:
    for name in ("audiobook_cover.jpg", "cover.jpeg", "cover.jpg", "cover.png"):
        path = output_dir / name
        if path.exists():
            return path
    return None


# ##################################################################
# generate chime
# create a pleasant 3-note chime sound effect
def generate_chime(output_path: Path) -> None:
    if output_path.exists():
        return
    cmd = [
        ffmpeg(),
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=523:sample_rate={SAMPLE_RATE}:duration=0.2",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=659:sample_rate={SAMPLE_RATE}:duration=0.2",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=784:sample_rate={SAMPLE_RATE}:duration=0.4",
        "-filter_complex",
        (
            "[0]afade=t=in:d=0.02,afade=t=out:st=0.15:d=0.05[a];"
            "[1]afade=t=in:d=0.02,afade=t=out:st=0.15:d=0.05[b];"
            "[2]afade=t=in:d=0.02,afade=t=out:st=0.3:d=0.1[c];"
            "[a][b][c]concat=n=3:v=0:a=1"
        ),
        "-ar",
        str(SAMPLE_RATE),
        str(output_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg chime generation failed: {result.stderr}")


# ##################################################################
# marker sound
# the per-chapter marker is a generated stinger.wav when one exists, else the
# deterministic synthesized chime.wav. Callers use this to stay consistent.
def marker_path(audio_dir: Path) -> Path | None:
    for name in ("stinger.wav", "chime.wav"):
        candidate = audio_dir / name
        if candidate.is_file():
            return candidate
    return None


# ##################################################################
# generate stinger
# generate the once-per-book chapter stinger via yue2 into audio/stinger.wav;
# on any failure fall back to the synthesized chime so a marker always exists.
def generate_stinger(output_dir: Path) -> Path:
    assets = _authored_assets(output_dir)
    if assets is not None:
        return assets["chapter_marker"]
    audio_dir = output_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    stinger_path = audio_dir / "stinger.wav"
    if stinger_path.is_file():
        return stinger_path
    from src import music_gen

    try:
        wav = music_gen.generate(
            output_dir,
            sid=music_gen.song_id(style=STINGER_STYLE, lyrics="", seed=STINGER_SEED, kind="stinger"),
            style=STINGER_STYLE,
            lyrics="",
            seed=STINGER_SEED,
            kind="stinger",
            title="chapter stinger",
        )
        import os

        os.link(wav, stinger_path)
        return stinger_path
    except music_gen.MusicGenerationError:
        chime_path = audio_dir / "chime.wav"
        generate_chime(chime_path)
        return chime_path


# ##################################################################
# apply intro bed
# mix a ducked instrumental bed under the intro narration, in place, with no
# duration change so the intro timeline stays valid. Omit it silently (one log
# line) if the bed cannot be generated or the intro is absent.
def apply_intro_bed(output_dir: Path) -> None:
    assets = _authored_assets(output_dir)
    intro_wav = output_dir / "audio" / "00-intro.wav"
    if not intro_wav.is_file():
        return
    from src import music_gen
    from src.media_tools import duck_mix

    if assets is None:
        try:
            bed = music_gen.generate(
                output_dir,
                sid=music_gen.song_id(style=INTRO_BED_STYLE, lyrics="", seed=INTRO_BED_SEED, kind="bed"),
                style=INTRO_BED_STYLE, lyrics="", seed=INTRO_BED_SEED, kind="bed", title="intro bed",
            )
        except music_gen.MusicGenerationError as error:
            print(f"  intro bed unavailable, omitting it ({error})")
            return
        tmp = intro_wav.with_name(".00-intro.bed.wav")
        try:
            duck_mix(intro_wav, bed, tmp)
            tmp.replace(intro_wav)
        finally:
            tmp.unlink(missing_ok=True)
        return

    bed = assets["intro_bed"]
    receipt_path = output_dir / "intro_bed_receipt.json"
    current = _sha256(intro_wav)
    rate, frames = _wav_info(intro_wav)
    recipe = {"version": 1, "bed_volume": 0.35, "fade_out": 2.0, "sample_rate": rate,
              "frames": frames, "algorithm": "duck_mix-v1"}
    binding = {"bed_sha256": _sha256(bed), "recipe": recipe}
    if receipt_path.exists():
        try:
            receipt = json.loads(receipt_path.read_text())
            if not isinstance(receipt, dict) or any(receipt.get(k) != v for k, v in binding.items()):
                raise ValueError("intro bed binding changed")
            if current == receipt["mixed_sha256"]:
                return
            if current != receipt["input_sha256"]:
                raise ValueError("intro does not match its receipt")
        except (OSError, KeyError, TypeError, json.JSONDecodeError) as error:
            raise ValueError("invalid intro bed receipt") from error
    with tempfile.TemporaryDirectory(dir=output_dir, prefix=".intro-mix-") as directory:
        work = Path(directory)
        mixed = work / "mixed.wav"
        exact = work / "exact.wav"
        duck_mix(intro_wav, bed, mixed, bed_volume=0.35, fade_out=2.0, sample_rate=rate)
        result = subprocess.run(
            [ffmpeg(), "-v", "error", "-y", "-i", str(mixed), "-af",
             f"apad,atrim=end_sample={frames}", str(exact)],
            capture_output=True, text=True, check=False,
        )
        if result.returncode or _wav_info(exact) != (rate, frames):
            raise RuntimeError(f"intro bed frame correction failed: {result.stderr}")
        receipt = {**binding, "input_sha256": current, "mixed_sha256": _sha256(exact)}
        pending = work / "receipt.json"
        pending.write_text(json.dumps(receipt, indent=2) + "\n")
        pending.replace(receipt_path)
        exact.replace(intro_wav)


def _announcement_text(title: str, chapter_name: str, chapter_file: Path) -> str:
    timeline = chapter_file.with_suffix(".timeline.json")
    if not timeline.exists() and not timeline.is_symlink():
        return f"{title}. {chapter_name}."
    try:
        data = json.loads(timeline.read_text(encoding="utf-8"))
        lines = data["lines"]
        if data["chapter"] != chapter_file.stem or not isinstance(lines, list):
            raise ValueError("invalid chapter or lines")
        for line in lines:
            if (not isinstance(line, dict) or type(line.get("index")) is not int
                    or not isinstance(line.get("speaker"), str) or not isinstance(line.get("text"), str)
                    or any(type(line.get(key)) not in (int, float)
                           or not math.isfinite(line[key]) for key in ("start", "end"))
                    or not 0 <= line["start"] <= line["end"]):
                raise ValueError("invalid line")
        first = next((line["text"] for line in lines if line["speaker"] == "narrator"), "")
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ValueError(f"Invalid chapter timeline {timeline}: {error}") from error
    if " ".join(first.split()).casefold() == " ".join(chapter_name.split()).casefold():
        return f"{title}."
    return f"{title}. {chapter_name}."


# ##################################################################
# generate all announcements
# create chime and per-chapter narrator announcement wavs via the TTS engine
def generate_all_announcements(output_dir: Path, title: str, chapter_files: list[Path]) -> None:
    audio_dir = output_dir / "audio"
    if not tts_engine.voices_ready(output_dir):
        return
    chime_path = audio_dir / "chime.wav"
    generate_chime(chime_path)
    jobs = []
    for chapter_file in chapter_files:
        announce_path = audio_dir / f"{chapter_file.stem}.announce.wav"
        if announce_path.exists():
            continue
        chapter_name = chapter_file.stem.split("-", 1)[-1].replace("_", " ").title()
        if chapter_name.lower() == "intro":
            continue
        announce_text = _announcement_text(title, chapter_name, chapter_file)
        jobs.append(
            {
                "speaker": "narrator",
                "text": announce_text,
                "output_path": announce_path,
            }
        )
    if jobs:
        print(f"  Generating {len(jobs)} announcements via {tts_engine.engine_name()}...")
        tts_engine.synthesize_jobs(jobs, output_dir)


# ##################################################################
# get audio duration
# get duration of audio file in seconds using ffprobe
def get_audio_duration(audio_path: Path) -> float:
    cmd = [
        ffprobe(),
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(audio_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {result.stderr}")
    return float(result.stdout.strip())


# ##################################################################
# generate silence
# create a silent audio file of specified duration
def generate_silence(duration_sec: float, output_path: Path, sample_rate: int = SAMPLE_RATE) -> None:
    cmd = [
        ffmpeg(),
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"anullsrc=r={sample_rate}:cl=mono",
        "-t",
        str(duration_sec),
        str(output_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg silence generation failed: {result.stderr}")


# ##################################################################
# concatenate audio files
# combine multiple audio files into one
def concatenate_audio_files(audio_files: list[Path], output_path: Path) -> None:
    if not audio_files:
        raise ValueError("No audio files to concatenate")
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        for audio_file in audio_files:
            f.write(f"file '{audio_file}'\n")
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
# write chapter metadata
# create ffmpeg chapter metadata file
def write_chapter_metadata(chapters: list[dict], output_path: Path) -> None:
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(";FFMETADATA1\n")
        for chapter in chapters:
            f.write("\n[CHAPTER]\n")
            f.write("TIMEBASE=1/1000\n")
            f.write(f"START={int(chapter['start'] * 1000)}\n")
            f.write(f"END={int(chapter['end'] * 1000)}\n")
            title = chapter["title"].replace("=", "\\=").replace(";", "\\;").replace("#", "\\#").replace("\\", "\\\\")
            f.write(f"title={title}\n")


# ##################################################################
# assemble m4b
# create final m4b audiobook with chapter markers
def assemble_m4b(
    output_dir: Path,
    title: str,
    author: str,
    max_chapters: int = 0,
    *,
    require_generated_cover: bool = False,
    generate_music_assets: bool | None = None,
) -> Path:
    audio_dir = output_dir / "audio"
    if not audio_dir.exists():
        raise ValueError("audio directory not found")
    authored = _authored_assets(output_dir)
    cache_path = output_dir / "authored_m4b_cache.json"
    if authored is None and cache_path.exists():
        raise ValueError("authored music manifest missing")
    book_name = output_dir.name
    m4b_path = output_dir / f"{book_name}.m4b"
    manifest = output_dir / AUDIOBOOK_ASSEMBLY_NAME
    cover_path = find_cover_image(output_dir)
    if require_generated_cover:
        from src.audiobook_cover import COVER_NAME, cover_is_current
        from src.audiobook_request import write_json
        from src.audiobook_verify import canonical_digest, manifest_is_intact
        from src.books_delivery import sha256_file

        cover_path = output_dir / COVER_NAME
        if not cover_is_current(output_dir, title, author):
            raise ValueError(f"{title} has no verified generated audiobook cover")
        cover_sha256 = sha256_file(cover_path)
        if m4b_path.is_file() and manifest.is_file():
            prior = json.loads(manifest.read_text())
            if (
                authored is None
                and manifest_is_intact(prior)
                and (prior.get("title"), prior.get("author"), prior.get("cover_sha256")) == (title, author, cover_sha256)
                and prior.get("m4b_sha256") == sha256_file(m4b_path)
            ):
                return m4b_path
    elif m4b_path.exists() and authored is None:
        return m4b_path
    chapter_files = sorted(
        f
        for f in audio_dir.glob("*.wav")
        if not f.stem.endswith(".announce") and f.stem not in {"chime", "stinger"}
        and (authored is None or (not f.name.startswith(".") and f.resolve() not in authored.values()))
    )
    if max_chapters > 0:
        chapter_files = chapter_files[:max_chapters]
    if not chapter_files:
        raise ValueError("No chapter audio files found")
    if (authored is not None and cache_path.exists() and (audio_dir / "00-intro.wav").is_file()
            and not (output_dir / "intro_bed_receipt.json").is_file()):
        raise ValueError("authored intro receipt missing")
    music_assets = GENERATE_MUSIC_ASSETS if generate_music_assets is None else generate_music_assets
    chime_path = None
    if music_assets or authored is not None:
        apply_intro_bed(output_dir)
        chime_path = generate_stinger(output_dir)
    if authored is not None and m4b_path.is_file() and cache_path.is_file():
        try:
            cache = json.loads(cache_path.read_text())
            inputs = _authored_cache_inputs(output_dir, title, author, max_chapters, cover_path, require_generated_cover)
            if cache == {"inputs": inputs, "m4b_sha256": _sha256(m4b_path)}:
                return m4b_path
        except (OSError, ValueError, TypeError):
            pass
    generate_all_announcements(output_dir, title, chapter_files)
    chime_path = chime_path or marker_path(audio_dir) or (audio_dir / "chime.wav")
    with tempfile.TemporaryDirectory() as tmpdir:
        work_dir = Path(tmpdir)
        chapter_silence_path = work_dir / "chapter_silence.wav"
        generate_silence(PAUSE_BETWEEN_CHAPTERS_SEC, chapter_silence_path)
        chime_silence_path = work_dir / "chime_silence.wav"
        generate_silence(PAUSE_AFTER_CHIME_SEC, chime_silence_path)
        announce_silence_path = work_dir / "announce_silence.wav"
        generate_silence(PAUSE_AFTER_ANNOUNCEMENT_SEC, announce_silence_path)
        interleaved = []
        chapter_info = []
        current_time = 0.0
        for chapter_file in chapter_files:
            chapter_name = chapter_file.stem.split("-", 1)[-1].replace("_", " ").title()
            announce_path = audio_dir / f"{chapter_file.stem}.announce.wav"
            chapter_start = current_time
            if chime_path.exists() and announce_path.exists():
                interleaved.append(chime_path)
                current_time += get_audio_duration(chime_path)
                interleaved.append(chime_silence_path)
                current_time += PAUSE_AFTER_CHIME_SEC
                interleaved.append(announce_path)
                current_time += get_audio_duration(announce_path)
                interleaved.append(announce_silence_path)
                current_time += PAUSE_AFTER_ANNOUNCEMENT_SEC
            duration = get_audio_duration(chapter_file)
            chapter_info.append(
                {
                    "title": chapter_name,
                    "start": chapter_start,
                    "end": current_time + duration,
                    "source": chapter_file.name,
                }
            )
            interleaved.append(chapter_file)
            current_time += duration
            interleaved.append(chapter_silence_path)
            current_time += PAUSE_BETWEEN_CHAPTERS_SEC
        number_duplicate_titles(chapter_info)
        full_audio_path = work_dir / "full.wav"
        concatenate_audio_files(interleaved, full_audio_path)
        metadata_path = work_dir / "metadata.txt"
        write_chapter_metadata(chapter_info, metadata_path)
        cmd = [
            ffmpeg(),
            "-y",
            "-i",
            str(full_audio_path),
        ]
        if cover_path:
            cmd += ["-i", str(cover_path)]
        cmd += [
            "-i",
            str(metadata_path),
        ]
        metadata_index = 2 if cover_path else 1
        cmd += [
            "-map_metadata",
            str(metadata_index),
            "-metadata",
            f"title={title}",
            "-metadata",
            f"artist={author}",
            "-metadata",
            f"album={title}",
            "-c:a",
            "aac",
            "-b:a",
            "64k",
        ]
        if cover_path:
            cmd += [
                "-map",
                "0:a",
                "-map",
                "1:v",
                "-c:v",
                "copy" if require_generated_cover else "mjpeg",
                "-disposition:v:0",
                "attached_pic",
            ]
        partial = m4b_path.with_name(f".{m4b_path.stem}.partial.m4b")
        cmd.append(str(partial))
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if result.returncode != 0:
                raise RuntimeError(f"ffmpeg m4b creation failed: {result.stderr}")
            partial.replace(m4b_path)
        finally:
            partial.unlink(missing_ok=True)
        if require_generated_cover:
            assembly = {
                "version": 1,
                "title": title,
                "author": author,
                "album": title,
                "chapters": chapter_info,
                "duration_seconds": current_time,
                "cover_name": cover_path.name,
                "cover_sha256": cover_sha256,
                "m4b_sha256": sha256_file(m4b_path),
            }
            write_json(manifest, {**assembly, "fingerprint": canonical_digest(assembly)})
    if authored is not None:
        from src.audiobook_request import write_json

        inputs = _authored_cache_inputs(output_dir, title, author, max_chapters, cover_path, require_generated_cover)
        write_json(cache_path, {"inputs": inputs, "m4b_sha256": _sha256(m4b_path)})
    return m4b_path
