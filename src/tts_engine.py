"""Pluggable TTS engine selection.

Three engines, chosen by ``local/config.toml`` under ``[tts].engine``:

  breeze  (default) — Breeze TTS 2 via arbiter ``tts-breeze``. Each character
                      gets a voice-DESIGNED reference clip (voices/<id>.wav)
                      which every line then clones, so timbre stays stable
                      across the whole book. Batched multi-item jobs.
  kokoro            — Kokoro-82M via arbiter ``tts-kokoro``. Hundreds of times
                      faster than qwen3-tts. Each character is mapped to a
                      kokoro voice (see kokoro_voices.py); no reference WAVs.
  qwen              — the original qwen3-tts path: design a reference WAV per
                      character (voice_clone) then clone per line.

The rest of the pipeline is engine-agnostic: it plans line jobs
({speaker, text, output_path}) and asks the engine to fill the WAVs and to
prepare per-character voices.
"""

from __future__ import annotations

import tomllib
from collections import defaultdict
from pathlib import Path


# ##################################################################
# configured engine
# Non-secret local selection is explicit; invalid names never fall through
# to another renderer. Breeze remains the committed default.
def configured_engine(path: Path | None = None) -> str:
    path = path or Path(__file__).resolve().parent.parent / "local" / "config.toml"
    config = tomllib.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    engine = str(config.get("tts", {}).get("engine", "breeze")).lower()
    if engine not in {"breeze", "kokoro", "qwen"}:
        raise ValueError(f"unsupported TTS engine {engine!r} in {path}")
    return engine


ENGINE = configured_engine()

# Optional per-production engine override. ``tts_engine.txt`` (beside the
# production, the same durable pattern as narrator_voice.txt) selects the engine
# for that one production; absent, the configured global engine applies. This is
# how a single book can be rendered with Kokoro (e.g. to pin the af_kore bank
# voice) without changing every future book. Unknown values fail closed.
PROJECT_ENGINE_FILE = "tts_engine.txt"
VALID_ENGINES = ("breeze", "kokoro", "qwen")


def project_engine(output_dir: Path | None = None) -> str:
    if output_dir is not None:
        path = Path(output_dir) / PROJECT_ENGINE_FILE
        if path.is_file():
            engine = path.read_text(encoding="utf-8").strip().lower()
            if engine not in VALID_ENGINES:
                raise ValueError(f"{path} pins unsupported TTS engine {engine!r}")
            return engine
    return ENGINE


# ##################################################################
# engine name
# the engine a production actually uses: a pinned per-project override when
# present, else the configured global engine.
def engine_name(output_dir: Path | None = None) -> str:
    return project_engine(output_dir)


# ##################################################################
# voices ready
# has the per-character voice preparation already been done for this engine?
def voices_ready(output_dir: Path) -> bool:
    from src.voice_assets import require_materialized_voices

    engine = engine_name(output_dir)
    require_materialized_voices(output_dir, engine)
    if engine == "breeze":
        return (output_dir / "breeze_voices.json").exists()
    if engine == "kokoro":
        return (output_dir / "kokoro_voices.json").exists()
    return (output_dir / "voices").exists()


# ##################################################################
# speaker set
# the set of valid speaker ids for the current engine
def speaker_set(output_dir: Path) -> set[str]:
    import json

    engine = engine_name(output_dir)
    if engine == "breeze":
        path = output_dir / "breeze_voices.json"
    elif engine == "kokoro":
        path = output_dir / "kokoro_voices.json"
    else:
        path = output_dir / "voices.json"
    if not path.exists():
        raise ValueError(f"{path.name} not found")
    return set(json.loads(path.read_text(encoding="utf-8")).keys())


# ##################################################################
# prepare voices
# create whatever per-character voice artifacts the engine needs
def prepare_voices(output_dir: Path) -> int:
    engine = engine_name(output_dir)
    if engine == "breeze":
        from src.breeze_voices import prepare_breeze_voices

        prepare_breeze_voices(output_dir)
        import json

        data = json.loads((output_dir / "breeze_voices.json").read_text(encoding="utf-8"))
        return len(data)
    if engine == "kokoro":
        from src.kokoro_voices import map_characters_to_voices

        map_characters_to_voices(output_dir)
        import json

        data = json.loads((output_dir / "kokoro_voices.json").read_text(encoding="utf-8"))
        return len(data)
    from src.voice_clone import clone_all_voices

    return len(clone_all_voices(output_dir))


# ##################################################################
# synthesize jobs
# fill every job's output_path WAV using the selected engine
def synthesize_jobs(jobs: list[dict], output_dir: Path) -> None:
    if not jobs:
        return
    from src.voice_assets import require_materialized_voices

    engine = engine_name(output_dir)
    require_materialized_voices(output_dir, engine, {job["speaker"] for job in jobs})
    if engine == "breeze":
        from src.arbiter_tts import tts_breeze_many, tts_kokoro_many
        from src.kokoro_voices import narrator_stock_voice

        pinned = narrator_stock_voice(output_dir)
        if pinned is not None:
            narrator_jobs = [{**j, "voice": pinned, "speed": 1.0} for j in jobs if j["speaker"] == "narrator"]
            char_jobs = [j for j in jobs if j["speaker"] != "narrator"]
            if narrator_jobs:
                tts_kokoro_many(narrator_jobs)
            if char_jobs:
                tts_breeze_many(char_jobs, output_dir)
            return
        tts_breeze_many(jobs, output_dir)
        return
    if engine == "kokoro":
        from src.arbiter_tts import tts_kokoro_many
        from src.kokoro_voices import load_voice_map

        vmap = load_voice_map(output_dir)
        default = vmap.get("narrator", ("af_heart", 1.0))
        kjobs = []
        for j in jobs:
            voice, speed = vmap.get(j["speaker"], default)
            kjobs.append({**j, "voice": voice, "speed": speed})
        tts_kokoro_many(kjobs)
        return
    # qwen: group by speaker so each ref WAV stays hot in the worker
    from src.arbiter_tts import tts_clone_many

    voices_dir = output_dir / "voices"
    by_speaker: dict[str, list[dict]] = defaultdict(list)
    for j in jobs:
        by_speaker[j["speaker"]].append(j)
    for speaker in sorted(by_speaker, key=lambda s: -len(by_speaker[s])):
        group = by_speaker[speaker]
        print(f"  speaker {speaker}: {len(group)} lines")
        tts_clone_many(group, ref_audio_path=voices_dir / f"{speaker}.wav")
