import fcntl
import json
import os
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from colorama import Fore, Style, init

from src import tts_engine
from src.audio_synth import pronunciation_cache_current, synthesize_all_chapters
from src.character_analysis import analyze_characters_sync
from src.epub_extract import get_output_dir
from src.m4b_assemble import assemble_m4b, m4b_has_pronunciation_binding
from src.movie_assemble import DEFAULT_RESOLUTION, assemble_movie, movie_has_resolution
from src.movie_images import generate_character_refs, generate_scene_images
from src.movie_storyboard import build_storyboard
from src.noveliser_import import (
    MANIFEST_NAME,
    import_noveliser,
    summary,
    verify_cast_frozen,
    verify_import,
)
from src.script_generate import generate_scripts_sync
from src.state import is_step_complete, mark_step_complete
from src.text_ingest import extract_any
from src.voice_description import generate_voices_sync

init(autoreset=True)


# ##################################################################
# voices_desc staleness
# a marked-complete voices_desc step is only authoritative while the cast
# inputs behind it are unchanged: characters.json digests and importer source
# context (via the cast-plan fingerprint) plus the persisted voices.json's own
# recorded fingerprint must all agree, else the step re-runs (no silent stale
# cache reuse) without destroying already-rendered audio steps.
def _voices_desc_stale(output_dir: Path) -> bool:
    characters_path = output_dir / "characters.json"
    voices_path = output_dir / "voices.json"
    if not characters_path.is_file() or not voices_path.is_file():
        return True
    try:
        characters = json.loads(characters_path.read_text(encoding="utf-8"))
        if not isinstance(json.loads(voices_path.read_text(encoding="utf-8")), dict):
            return True
    except (json.JSONDecodeError, OSError):
        return True
    from src.cast_plan import (
        SIDECAR_VOICES,
        artifact_matches_plan,
        load_plan,
        plan_is_stale,
    )

    if plan_is_stale(output_dir, characters):
        return True
    plan_fingerprint = None
    plan_path = output_dir / "cast_plan.json"
    if plan_path.is_file():
        try:
            plan_fingerprint = json.loads(plan_path.read_text(encoding="utf-8")).get("fingerprint")
        except (json.JSONDecodeError, OSError):
            plan_fingerprint = None
    return plan_fingerprint is None or not artifact_matches_plan(output_dir, SIDECAR_VOICES, load_plan(output_dir))


@contextmanager
def _time_step(output_dir: Path, step: str):
    t0 = time.time()
    started = datetime.now(UTC).isoformat()
    try:
        yield
    finally:
        elapsed = time.time() - t0
        rec = {"step": step, "started": started, "seconds": round(elapsed, 2)}
        with (output_dir / "timings.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"  {Fore.CYAN}⏱  {step}: {elapsed:.1f}s{Style.RESET_ALL}")


# ##################################################################
# print step
# print a step header
def print_step(step_num: int, name: str) -> None:
    print(f"\n{Fore.BLUE}[Step {step_num}]{Style.RESET_ALL} {Fore.WHITE}{name}{Style.RESET_ALL}")


# ##################################################################
# print done
# print step completion
def print_done(message: str) -> None:
    print(f"  {Fore.GREEN}✓{Style.RESET_ALL} {message}")


# ##################################################################
# print skip
# print step skip message
def print_skip(message: str) -> None:
    print(f"  {Fore.YELLOW}→{Style.RESET_ALL} {message}")


# ##################################################################
# acquire lock
# single-runner guard: exactly one pipeline may work a project at a time.
# Two concurrent runs race the same script/audio files and triple the LLM
# queue (this actually happened — degraded scripts, cancelled TTS batches).
def acquire_lock(output_dir: Path) -> Path:
    lock = output_dir / ".pipeline.lock"
    # The exclusive advisory lock is taken on the lock file itself, so acquiring
    # leaves exactly the one artifact this project already published. A separate
    # guard file would be a new foreign entry in every project directory.
    with lock.open("a+b") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        # an append-mode descriptor is positioned at EOF, so seek before reading:
        # otherwise the holder is read as empty and a live lock is stolen.
        guard.seek(0)
        holder = guard.read().decode("utf-8", "replace").strip()
        try:
            pid = int(holder)
            os.kill(pid, 0)  # alive?
        except (ProcessLookupError, ValueError):
            pass  # stale lock from a dead run, or no usable pid
        else:
            raise SystemExit(f"pipeline already running for {output_dir.name} (pid {pid}) — refusing to start a second")
        guard.seek(0)
        guard.truncate()
        guard.write(str(os.getpid()).encode("utf-8"))
        guard.flush()
    return lock


# ##################################################################
# release lock
def release_lock(lock: Path) -> None:
    lock.unlink(missing_ok=True)


# ##################################################################
# run pipeline
# execute the full book-reader pipeline
def run_pipeline(epub_path: Path, resolution: int = DEFAULT_RESOLUTION) -> Path:
    output_dir = get_output_dir(epub_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    lock = acquire_lock(output_dir)
    try:
        if (output_dir / MANIFEST_NAME).exists():
            raise SystemExit(
                f"{output_dir.name} was imported from a noveliser project; run ./run noveliser <project> "
                "(re-scripting it would discard the supplied speaker attribution)"
            )
        return _run_pipeline_locked(epub_path, output_dir, resolution)
    finally:
        release_lock(lock)


# ##################################################################
# run noveliser pipeline
# import a finished noveliser project's speaker-attributed script (or resume it), then run
# the normal production steps; extract/characters/scripts never call an LLM for it.
def run_noveliser_pipeline(
    project: Path,
    resolution: int = DEFAULT_RESOLUTION,
    speaker_aliases: dict[str, str] | None = None,
    reimport: bool = False,
    import_only: bool = False,
    style: str | None = None,
    scene_seconds: float = 0.0,
) -> Path | None:
    project = project.resolve()
    output_dir = get_output_dir(project)
    output_dir.mkdir(parents=True, exist_ok=True)
    lock = acquire_lock(output_dir)
    try:
        manifest = import_noveliser(project, output_dir, speaker_aliases, reimport)
        print(summary(manifest))
        if style:
            (output_dir / "style.txt").write_text(style, encoding="utf-8")
        if scene_seconds:
            (output_dir / "scene_seconds.txt").write_text(str(scene_seconds), encoding="utf-8")
        if import_only:
            return None
        return _run_pipeline_locked(project, output_dir, resolution, imported=manifest)
    finally:
        release_lock(lock)


# ##################################################################
# run audiobook pipeline
# audiobook-only production into an explicit project directory: the same
# extract..m4b steps, an original generated cover, and no storyboard/images/movie.
def run_audiobook_pipeline(
    source: Path,
    output_dir: Path,
    display_author: str | None = None,
    series_required_characters: list[str] | None = None,
    prepare_only: bool = False,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    from src.casting_llm import cast_router_scope, project_cast_router

    # A per-project cast_route.txt pins casting (and the extract/voices LLM steps)
    # to an approved scoped route for this one production; absent, the global
    # [llm] router is unchanged. This is what keeps Dragonflight casting moving
    # on native Ollama while the shared 35b shim is down.
    with cast_router_scope(project_cast_router(output_dir)):
        lock = acquire_lock(output_dir)
        try:
            return _run_pipeline_locked(
                source,
                output_dir,
                DEFAULT_RESOLUTION,
                imported=imported_audiobook_manifest(output_dir),
                audiobook_only=True,
                display_author=display_author,
                series_required_characters=series_required_characters,
                prepare_only=prepare_only,
            )
        finally:
            release_lock(lock)


# ##################################################################
# prepare audiobook
# the text-only half of run_audiobook_pipeline (extract, characters, voice
# descriptions, scripts): same project lock, LLM route and completion markers,
# so the later full run skips it. It never touches a speech engine.
def prepare_audiobook(
    source: Path,
    output_dir: Path,
    display_author: str | None = None,
    series_required_characters: list[str] | None = None,
) -> None:
    run_audiobook_pipeline(source, output_dir, display_author, series_required_characters, prepare_only=True)


# ##################################################################
# imported audiobook manifest
# An audiobook project that holds a verified noveliser import narrates the
# noveliser's supplied speakers and frozen cast: the run reuses the imported
# scripts instead of re-attributing the text with an LLM. A project with no
# import returns None; a tampered or stale import fails closed.
def imported_audiobook_manifest(output_dir: Path) -> dict | None:
    from src.noveliser_import import read_manifest, verify_import

    if read_manifest(output_dir) is None:
        return None
    return verify_import(output_dir)


def _run_pipeline_locked(
    epub_path: Path,
    output_dir: Path,
    resolution: int,
    imported: dict | None = None,
    audiobook_only: bool = False,
    display_author: str | None = None,
    series_required_characters: list[str] | None = None,
    prepare_only: bool = False,
) -> Path:
    print(f"{Fore.CYAN}Book Reader Pipeline{Style.RESET_ALL}")
    print(f"  Input: {epub_path}")
    print(f"  Output: {output_dir}")
    pipeline_t0 = time.time()
    if imported is not None:
        print_step(1, "Noveliser import (supplied speakers, no re-attribution)")
        print_done(f"{len(imported['chapters'])} chapters, {imported['total_lines']} lines verified against source")
        title, author = imported["title"], imported["author"]
    elif is_step_complete(output_dir, "extract"):
        print_step(1, "Extract chapters")
        print_skip("Already extracted")
        title_line = (output_dir / "chapters" / "00-intro.txt").read_text().split(" by ", 1)
        title = title_line[0].strip()
        author = title_line[1].split(", narrated by")[0].strip() if len(title_line) > 1 else "Unknown"
    else:
        print_step(1, "Extract chapters")
        with _time_step(output_dir, "extract"):
            title, author, written = extract_any(epub_path, output_dir)
        print_done(f"Extracted {len(written)} chapter files")
        mark_step_complete(output_dir, "extract")
    if imported is not None and display_author and display_author != author:
        # the imported intro and scripts are frozen; the import must name the requested author
        raise ValueError(f"imported author {author!r} differs from the requested author {display_author!r}")
    if display_author and display_author != author:
        # EPUB metadata like "McCaffrey Anne": the request's spelling is what is spoken, tagged and printed
        from src.epub_extract import intro_text

        (output_dir / "chapters" / "00-intro.txt").write_text(intro_text(title, display_author), encoding="utf-8")
        author = display_author
    print_step(2, "Analyze characters with Claude Haiku")
    if imported is not None:
        print_skip(f"Cast imported from noveliser and frozen ({len(imported['identities'])} identities)")
    elif is_step_complete(output_dir, "characters"):
        print_skip("Characters already analyzed")
    else:
        with _time_step(output_dir, "characters"):
            analyze_characters_sync(output_dir, title, author)
        print_done("Character analysis complete")
        # the series contract is checked HERE, on the fresh cast, so a missing
        # required returning character fails in seconds instead of after a
        # whole render (the existing validator, scoped to the contract)
        from src.series_voices import require_series_cast

        fresh_cast = json.loads((output_dir / "characters.json").read_text(encoding="utf-8"))
        verified = require_series_cast(output_dir, fresh_cast, series_required_characters)
        if verified:
            print_done(f"Series cast verified before synthesis: {', '.join(verified)}")
        mark_step_complete(output_dir, "characters")
    print_step(3, "Generate voice descriptions")
    if is_step_complete(output_dir, "voices_desc") and not _voices_desc_stale(output_dir):
        print_skip("Voice descriptions already generated")
    else:
        with _time_step(output_dir, "voices_desc"):
            generate_voices_sync(output_dir)
        print_done("Voice descriptions generated")
        mark_step_complete(output_dir, "voices_desc")
    if imported is not None:
        verify_cast_frozen(output_dir, imported)
    print_step(4, f"Prepare character voices ({tts_engine.engine_name(output_dir)})")
    if prepare_only:
        print_skip("Left for the full run: voice clips need the speech engine")
    elif is_step_complete(output_dir, "voices_clone"):
        if not tts_engine.voices_ready(output_dir):
            raise ValueError(f"completed voice preparation has missing assets in {output_dir}; explicitly recast")
        print_skip("Voices already prepared")
    else:
        with _time_step(output_dir, "voices_clone"):
            n_voices = tts_engine.prepare_voices(output_dir)
        print_done(f"Prepared {n_voices} character voices")
        mark_step_complete(output_dir, "voices_clone")
    print_step(5, "Generate scripts with Claude Haiku")
    if imported is not None:
        verify_import(output_dir)
        print_done("Imported noveliser scripts verified exact (no LLM re-attribution)")
        if not is_step_complete(output_dir, "scripts"):
            mark_step_complete(output_dir, "scripts")
    elif is_step_complete(output_dir, "scripts"):
        print_skip("Scripts already generated")
    else:
        with _time_step(output_dir, "scripts"):
            scripts = generate_scripts_sync(output_dir)
        print_done(f"Generated {len(scripts)} script files")
        mark_step_complete(output_dir, "scripts")
    if prepare_only:
        return output_dir
    print_step(6, "Synthesize audio with voice cloning")
    from src.voice_assets import require_audio_binding

    require_audio_binding(output_dir, output_dir / "audio", tts_engine.engine_name(output_dir))
    from src.pronunciation import ensure_lexicon, lexicon_digest

    audio_complete = is_step_complete(output_dir, "audio")
    audio_current = audio_complete and pronunciation_cache_current(output_dir)
    if audio_current:
        print_skip("Audio already synthesized")
    else:
        if not audio_complete:
            ensure_lexicon(output_dir)
        with _time_step(output_dir, "audio"):
            audio_files = synthesize_all_chapters(output_dir)
        print_done(f"Synthesized {len(audio_files)} audio segments")
        mark_step_complete(output_dir, "audio")
    if audiobook_only:
        from src.audiobook_cover import generate_audiobook_cover

        # the generated cover (an edit of the EPUB's own cover) is what assemble_m4b embeds
        print_step(7, "Generate audiobook cover")
        print_done(f"Cover {generate_audiobook_cover(output_dir, title, author).name}")
    print_step(7, "Assemble M4B audiobook")
    if audiobook_only:
        with _time_step(output_dir, "m4b"):
            m4b_path = assemble_m4b(output_dir, title, author, require_generated_cover=True, generate_music_assets=True)
        print_done(f"Audiobook {m4b_path.name}")
        mark_step_complete(output_dir, "m4b")
    elif (
        audio_current and is_step_complete(output_dir, "m4b")
        and not m4b_has_pronunciation_binding(output_dir)
        and not lexicon_digest(output_dir)
    ):
        print_skip("M4B already assembled")
        m4b_path = output_dir / f"{output_dir.name}.m4b"
    else:
        with _time_step(output_dir, "m4b"):
            m4b_path = assemble_m4b(output_dir, title, author, generate_music_assets=True)
        print_done(f"Created {m4b_path.name}")
        mark_step_complete(output_dir, "m4b")
    if audiobook_only:
        print(f"\n{Fore.GREEN}Complete!{Style.RESET_ALL} Audiobook: {m4b_path}")
        return m4b_path
    print_step(8, "Build movie storyboard (~30s scenes)")
    if is_step_complete(output_dir, "storyboard"):
        print_skip("Storyboard already built")
    else:
        with _time_step(output_dir, "storyboard"):
            build_storyboard(output_dir, title)
        print_done("Storyboard built")
        mark_step_complete(output_dir, "storyboard")
    print_step(9, "Generate title page (qwen-image key art + tagline)")
    if is_step_complete(output_dir, "titlepage"):
        print_skip("Title page already generated")
    else:
        with _time_step(output_dir, "titlepage"):
            from src.title_page import generate_title_page

            generate_title_page(output_dir, title, author)
        print_done("Title page generated")
        mark_step_complete(output_dir, "titlepage")
    print_step(10, "Generate character reference portraits (qwen-image)")
    if is_step_complete(output_dir, "refimages"):
        print_skip("Character refs already generated")
    else:
        with _time_step(output_dir, "refimages"):
            refs = generate_character_refs(output_dir)
        print_done(f"Generated {len(refs)} character portraits")
        mark_step_complete(output_dir, "refimages")
    print_step(11, "Generate scene images (qwen-image)")
    if is_step_complete(output_dir, "sceneimages"):
        print_skip("Scene images already generated")
    else:
        with _time_step(output_dir, "sceneimages"):
            scene_images = generate_scene_images(output_dir)
        print_done(f"Generated {len(scene_images)} scene images")
        mark_step_complete(output_dir, "sceneimages")
    print_step(12, "Assemble movie (Ken Burns pan/zoom + narration)")
    if is_step_complete(output_dir, "movie") and movie_has_resolution(output_dir, resolution):
        print_skip(f"Movie already assembled at {resolution}p")
        movie_path = output_dir / "movie" / "movie.mp4"
    else:
        with _time_step(output_dir, "movie"):
            movie_path = assemble_movie(output_dir, title, resolution)
        print_done(f"Created {movie_path.name}")
        mark_step_complete(output_dir, "movie")
    total = time.time() - pipeline_t0
    with (output_dir / "timings.jsonl").open("a", encoding="utf-8") as f:
        f.write(
            json.dumps(
                {
                    "step": "TOTAL",
                    "started": datetime.now(UTC).isoformat(),
                    "seconds": round(total, 2),
                }
            )
            + "\n"
        )
    mins = total / 60
    print(f"\n{Fore.GREEN}Complete!{Style.RESET_ALL} Audiobook: {m4b_path}")
    print(f"{Fore.GREEN}Movie:{Style.RESET_ALL} {movie_path}")
    print(f"{Fore.CYAN}⏱  Total pipeline: {total:.0f}s ({mins:.1f} min){Style.RESET_ALL}")
    return m4b_path
