![](banner.jpg)

# Book Reader

Turn a book or short story into an **audiobook movie**: a multi-voice narrated
production where every character speaks in their own AI-designed voice, and the
narration plays over cinematic illustrations that slowly pan and zoom — an
audiobook you can watch.

## What it does

Give it an EPUB (or a plain `.md` / `.txt` story) and it produces:

- **`*.m4b`** — a chaptered audiobook. A narrator voice reads the prose; every
  character's dialogue is spoken in that character's own voice (Breeze TTS 2,
  voice-designed from the character's description and then cloned line-by-line
  for perfect consistency).
- **`movie/movie.mp4`** — the audiobook plus a moving picture track: every ~30
  seconds of narration gets its own cinematic illustration (Qwen-Image-2.1),
  conditioned on per-character reference portraits so faces stay consistent,
  rendered with slow Ken Burns pans and zooms so the picture never sits still.

## Pipeline

| Step | Name | Description |
|------|------|-------------|
| 1 | `extract` | EPUB → chapter text (or chapter-chunk a .md/.txt story) |
| 2 | `characters` | LLM identifies every character + physical description |
| 3 | `voices` | LLM writes a voice description per character |
| 4 | `clone` | Breeze voice-designs a reference clip per character |
| 5 | `scripts` | LLM converts chapters to speaker-attributed dialogue (opt-in: fine-tuned scriptor model) |
| 6 | `audio` | Breeze clones each line (batched), concatenated per chapter |
| 7 | `m4b` | Chaptered M4B with cover + chapter chimes |
| 8 | `storyboard` | ~30s scenes aligned to line boundaries + image prompts |
| 9 | `refimages` | Qwen-Image-2.1 identity portrait per character |
| 10 | `sceneimages` | Qwen-Image-2.1 16:9 still per scene, character-conditioned |
| 11 | `movie` | Ken Burns pan/zoom segments, frame-exact mux with narration |

## Usage

```bash
./run install                     # one-time: create venv + deps
./run create book.epub --resolution 480  # full pipeline, 480p default (or 720p/1080p)
./run noveliser /path/to/finished/project --import-only  # annotated scripts, no model/TTS work
./run noveliser /path/to/finished/project  # import/resume, then produce narration/movie
./run hour full-book.txt --hour 1          # resumable first ≤3600s production hour (Breeze, Qwen-Image-2.1 864×480 sources, 854×480 final)
./run step movie book.epub --resolution 1080  # render just the movie at 1080p
./run serve                       # inspect UI
./run deploy                      # register the UI as an auto service (port 8769)
./run test <target>               # run tests
./run lint                        # ruff
```

## Casting and annotated novels

The whole cast shares an evidence-based `cast_plan.json`: gender, age, vocal character and accent follow each character's profile. People raised together share appropriate accent constraints without becoming the same voice. Visitors keep their original accents; living in the same place or sharing a scene does not erase different backgrounds. Unsupported accents are not silently replaced with a convenient Kokoro voice.

A finished noveliser folder can supply `audio_chapter_N.json` and character metadata directly. Imported lines and speaker identities are verified exactly, with no second LLM attribution pass. `--reimport` archives changed source projects explicitly; incompatible existing voice/audio caches fail closed instead of mixing old and new performances.

## Long-book hourly production

`./run hour SOURCE --hour N` produces exactly one durable production hour from a full source. It extracts the source once, analyzes and scripts only the chapters needed for that hour, and records the next chapter/piece cursor in `hours.json` only after the 854×480 movie succeeds. The output is `output/<source-stem>/hours/hour-NNN/movie/movie.mp4` and is rejected if it exceeds 3600 seconds. Chapter order is numeric even after chapter 99.

The project-root `characters.json`, `voices.json`, `breeze_voices.json`, `voices/`, and `refs/` are shared across hours. Existing identities, Breeze reference clips, and portraits are never replaced; later hours append new cast only. Hour scenes are 20 seconds (about three images per minute), generated only through the sanctioned `qwen-image` / Qwen-Image-2.1 Diffusers route at 864×480, centre-cropped and rendered as an 854×480 Ken Burns movie. No IGS route is used. Hourly scenes condition only on the clean style reference and canonical character portraits; they never use a previous scene as an image reference.

## Speaker attribution (scriptor)

Chapter scripts come from `scriptor`, a Qwen3-0.6B LoRA fine-tune trained in `~/src/scriptor` on PDNC/LitBank gold
annotations plus synthetic stories (including transcripts with no quote marks). `src/scriptor_attribution.py` sends
~2200-character passages with the previous 10 script lines and a narrowed speaker list; the model returns
`{"speaker": "words"}` JSONL, and every script line is then cut from the chapter itself, so a script always rebuilds
the source byte-for-byte. It is served by native Ollama as `scriptor:v1-1000` on the boringstack (`10.0.0.42:11434`)
with this Mac's Ollama as the ICMP-gated backup. It is OPT-IN so an in-progress production keeps its existing
qwen span classifier; enable it in `local/config.toml`:

```toml
[scriptor]
enabled = true
model = "scriptor:v1-1000"
```

On held-out PDNC novels it attributes 88.6% of words correctly (previous qwen3.6-35b span classifier: 62.7%), with
narration misread as speech at 1.3% (was 10.2%) and speech misread as narration at 0.6% (was 18.3%).

## The inspect UI

`./run deploy` registers `book-reader-inspect` on http://127.0.0.1:8769 —
projects, pipeline progress, per-character voice clips and portraits, the
storyboard filmstrip, and inline playback of the audiobook and movie.

## Infrastructure

- **TTS**: Breeze TTS 2 via the arbiter `tts-breeze` adapter on spark
  (10.0.0.254:8400). Lines are batched 40-per-job and sliced back apart.
- **Images**: arbiter `qwen-image` (Qwen-Image-2.1, owner-sanctioned).
- **LLM**: `src/llm.py` uses the machine-local configured primary; only failed ICMP reachability permits its verified loopback backup. Model identities and routing are in gitignored `local/config.toml`.
- `local/config.toml` `[tts] engine = "breeze"` selects `breeze`, `kokoro`, or `qwen` (default Breeze).

## Pronunciation across a series

`pronunciation.json` contains approved `entries` from written spelling to TTS
respelling. The nearest explicit entry for a spelling wins. Routing aliases
and nicknames in cast metadata do not supply pronunciations.

Only after confirming that two display names belong to the same character and
should be spoken the same way, an editor can add `verified_same_spoken` to the
child lexicon. Each spelling names its local cast ID, the linked ancestor
project (relative to the child or absolute), that project's cast ID, and its
canonical spelling. Both display names and an explicit ancestor pronunciation
must exist. A declaration applies only to that production, and an explicit
entry for the variant still wins. For example:

```json
{
  "format": "pronunciation-lexicon-v1",
  "entries": {},
  "verified_same_spoken": {
    "Qev-rin": {
      "owner": "local-id",
      "ancestor_project": "../parent-production",
      "ancestor_owner": "ancestor-id",
      "canonical": "Qevrin"
    }
  }
}
```

This affects narration sent to TTS, not source scripts, display text or authored
music. A hand-edited lexicon is pinned and will not be redrafted.

## Authored audiobook music

A project can supply `music_assets.json` to use two existing WAV files instead
of generating music. Both paths are relative to the project and must remain
inside it; replace the example hashes with the full lowercase SHA-256 of each
file (`shasum -a 256`). Additional provenance fields are permitted.

```json
{
  "version": 1,
  "intro_bed": {"path": "music/bed.wav", "sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"},
  "chapter_marker": {"path": "audio/chime.wav", "sha256": "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789"}
}
```

Invalid, missing, empty, undecodable, escaped or hash-mismatched assets stop
assembly. Without the manifest existing music behavior is unchanged. The
project-root `intro_bed_receipt.json` binds the original intro, bed and mix
recipe to the resulting intro; retries do not mix twice. To change the bed or
recipe, restore the original unmixed intro and remove its receipt together.
Keep original narration separately; no backup WAV belongs in `audio/`.
