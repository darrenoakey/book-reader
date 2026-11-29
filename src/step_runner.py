import json
import sys
from pathlib import Path

from colorama import Fore, Style, init

from src.audio_synth import synthesize_all_chapters
from src.character_analysis import analyze_characters_sync
from src.epub_extract import get_output_dir
from src.m4b_assemble import assemble_m4b
from src.movie_assemble import DEFAULT_RESOLUTION, SUPPORTED_RESOLUTIONS, assemble_movie
from src.movie_images import generate_character_refs, generate_scene_images
from src.movie_storyboard import build_storyboard
from src.noveliser_import import (
    NoveliserImportError,
    import_noveliser,
    read_manifest,
    summary,
    verify_cast_frozen,
    verify_import,
)
from src.script_generate import generate_scripts_sync
from src.state import mark_step_complete
from src.text_ingest import extract_any
from src.voice_description import generate_voices_sync

init(autoreset=True)


# ##################################################################
# get book info
# extract title and author from intro file
def get_book_info(output_dir: Path) -> tuple[str, str]:
    intro = (output_dir / "chapters" / "00-intro.txt").read_text()
    parts = intro.split(" by ", 1)  # maxsplit=1: "narrated by X" also contains " by "
    title = parts[0]
    author = parts[1].split(", narrated by")[0] if len(parts) > 1 else "Unknown"
    return title.strip(), author.strip()


# ##################################################################
# noveliser step
# an imported noveliser project replaces extract/characters/scripts with import and exact
# verification (never an LLM); every other step first passes the resume gate. Returns an exit
# code when the step is fully handled here, else None for the shared step implementations.
def noveliser_step(step: str, source: Path, output_dir: Path) -> int | None:
    manifest = read_manifest(output_dir)
    if not source.is_dir():
        if manifest is not None:
            raise NoveliserImportError(
                f"{output_dir.name} is a noveliser import; pass its noveliser project folder, not {source.name}"
            )
        return None
    if step == "extract":
        print(summary(import_noveliser(source, output_dir)))
        return 0
    if manifest is None:
        raise NoveliserImportError(f"{source} is not imported yet: run ./run noveliser {source} --import-only")
    verify_import(output_dir)
    if step == "characters":
        chars = json.loads((output_dir / "characters.json").read_text(encoding="utf-8"))
        print(f"Imported cast is frozen: {len(chars)} identities")
        for char_id, info in chars.items():
            print(f"  {char_id}: {info['name']}")
        return 0
    if step == "scripts":
        print(f"Imported noveliser scripts verified exact: {manifest['total_lines']} lines (no LLM re-attribution)")
        mark_step_complete(output_dir, "scripts")
        return 0
    return None


# ##################################################################
# run step
# execute a single pipeline step
def run_step(step: str, epub_path: Path, max_chapters: int = 0, resolution: int = DEFAULT_RESOLUTION) -> int:
    output_dir = get_output_dir(epub_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        imported = noveliser_step(step, epub_path, output_dir)
    except NoveliserImportError as error:
        print(f"noveliser import refused: {error}")
        return 2
    if imported is not None:
        return imported

    if step == "extract":
        title, author, written = extract_any(epub_path, output_dir)
        print(f"Extracted {len(written)} files")
        mark_step_complete(output_dir, "extract")

    elif step == "characters":
        title, author = get_book_info(output_dir)
        analyze_characters_sync(output_dir, title, author)
        chars = json.loads((output_dir / "characters.json").read_text())
        print(f"Found {len(chars)} characters")
        for char_id, info in chars.items():
            print(f"  {char_id}: {info['name']}")
        mark_step_complete(output_dir, "characters")

    elif step == "voices":
        from src.pipeline import _voices_desc_stale

        if _voices_desc_stale(output_dir):
            print("cast inputs changed — regenerating voice descriptions")
        generate_voices_sync(output_dir)
        voices = json.loads((output_dir / "voices.json").read_text())
        print(f"\n{Fore.CYAN}Generated {len(voices)} voice descriptions:{Style.RESET_ALL}\n")
        for char_id, info in voices.items():
            print(f"{Fore.GREEN}{char_id}{Style.RESET_ALL}")
            print(f"  {info['description']}\n")
        if read_manifest(output_dir) is not None:
            verify_cast_frozen(output_dir, read_manifest(output_dir))
        mark_step_complete(output_dir, "voices_desc")

    elif step == "clone":
        from src import tts_engine

        n = tts_engine.prepare_voices(output_dir)
        print(f"Prepared {n} character voices ({tts_engine.engine_name()})")
        mark_step_complete(output_dir, "voices_clone")

    elif step == "scripts":
        scripts = generate_scripts_sync(output_dir)
        print(f"Generated {len(scripts)} script files")
        mark_step_complete(output_dir, "scripts")

    elif step == "audio":
        from src.pronunciation import ensure_lexicon

        # Idempotent: drafts pronunciation.json once from the cast; an existing
        # (possibly hand-edited) lexicon is a pinned decision and never regen'd.
        ensure_lexicon(output_dir)
        audio = synthesize_all_chapters(output_dir, max_chapters=max_chapters)
        print(f"Synthesized {len(audio)} audio segments")
        if max_chapters == 0:
            mark_step_complete(output_dir, "audio")

    elif step == "m4b":
        title, author = get_book_info(output_dir)
        m4b = assemble_m4b(output_dir, title, author, max_chapters=max_chapters, generate_music_assets=True)
        print(f"Created {m4b}")
        if max_chapters == 0:
            mark_step_complete(output_dir, "m4b")

    elif step == "storyboard":
        title, _ = get_book_info(output_dir)
        path = build_storyboard(output_dir, title)
        import json as _json

        scenes = _json.loads(path.read_text())["scenes"]
        print(f"Built storyboard: {len(scenes)} scenes")
        mark_step_complete(output_dir, "storyboard")

    elif step == "titlepage":
        title, author = get_book_info(output_dir)
        from src.title_page import generate_title_page

        page = generate_title_page(output_dir, title, author)
        print(f"Generated {page}")
        mark_step_complete(output_dir, "titlepage")

    elif step == "refimages":
        refs = generate_character_refs(output_dir)
        print(f"Generated {len(refs)} character reference portraits")
        mark_step_complete(output_dir, "refimages")

    elif step == "sceneimages":
        images = generate_scene_images(output_dir)
        print(f"Generated {len(images)} scene images")
        mark_step_complete(output_dir, "sceneimages")

    elif step == "movie":
        title, _ = get_book_info(output_dir)
        movie = assemble_movie(output_dir, title, resolution)
        print(f"Created {movie}")
        mark_step_complete(output_dir, "movie")

    else:
        print(f"Unknown step: {step}")
        print(
            "Valid steps: extract, characters, voices, scripts, audio, m4b, storyboard, titlepage, refimages, sceneimages, movie"
        )
        return 1

    return 0


# ##################################################################
# main
# entry point for step runner
def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="step_runner")
    parser.add_argument("step")
    parser.add_argument("epub_path")
    parser.add_argument("--max-chapters", type=int, default=0, help="Limit to first N chapters")
    parser.add_argument(
        "--resolution",
        type=int,
        choices=sorted(SUPPORTED_RESOLUTIONS),
        default=DEFAULT_RESOLUTION,
        help="Movie vertical resolution (default: 720)",
    )
    args = parser.parse_args(argv)
    return run_step(args.step, Path(args.epub_path), max_chapters=args.max_chapters, resolution=args.resolution)


if __name__ == "__main__":
    sys.exit(main())
