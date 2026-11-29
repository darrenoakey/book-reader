<!-- >>> greenline >>> -->
## Greenline gate — how merges work here

This repo is gated by **greenline**. Read `docs/greenline.md` and `docs/DOCTRINE.md`
before writing code or tests.

**Invariants (never violate):**
- `main` == what prod runs == green, always.
- The canonical checkout is pristine — never edit it by hand.
- All work happens in worktrees branched from last-green.
- Every merge goes through the serialized gate: change-impact `check` + real `deploy`.

**Your workflow:**
1. `greenline worktree <name>` — get a worktree at `/Volumes/Gumby/worktrees/greenline/book-reader/<name>` on branch `gl/<name>`.
2. Do your work there. Co-design tests + code per docs/DOCTRINE.md (parallel-safe, namespaced, no global-state assertions, OS-assigned ports, probe the exact host:port instead of machine-wide `lsof`/`netstat`/`ss`/`fuser` scans; never mock other services — make real calls fast with a content-addressed record/replay cache).
3. Commit in your worktree. Then `greenline submit` (from that worktree).
4. The gate squash-merges, runs `./run check`, fast-forwards `main`, runs `./run deploy`, and publishes. It rolls back prod automatically if deploy fails.
5. On success: `greenline done` to remove your worktree + branch.

**Never** commit or push on `main` — hooks hard-lock it (reference-transaction
cannot be bypassed with `--no-verify`; pre-commit/pre-push refuse too). Never edit the
canonical checkout. If the gate reports a conflict, rebase your worktree on
`main` and resubmit. If commits somehow reached `main` outside the
gate (legacy workflow, hotfix), run `greenline adopt` to gate them in place —
greenline never discards commits on `main`.

Diagnose with `greenline status` and `greenline doctor` (`--fix` to reconcile).
<!-- <<< greenline <<< -->

## Casting, annotated imports, and verification

- `./run noveliser PROJECT --import-only` accepts the noveliser's finished folder, preserving its supplied speakers and text without LLM re-attribution. `./run noveliser PROJECT` continues through narration/movie production. Script-only minor characters are real declared identities even when absent from the supplementary character sheet; never map them to narrator.
- `cast_plan.json` is the shared evidence-based casting plan. Accent follows formative background, not the current scene/address: an American visiting France stays American; French locals retain their accents. Shared-upbringing cohorts preserve supported individual exceptions. Never infer acoustic traits from names or race.
- `voices_plan.json` / `kokoro_voices_plan.json` bind descriptions/mappings to both plan contents and actual artifact bytes. Existing materialized clips/audio fail closed on incompatible recasting; archive/reimport explicitly rather than mix old and new voices. Kokoro cannot provide French-accented English by substituting its French-language pack; use the default voice-design engine for unsupported accents.
- Worktrees and the gate need the machine's authoritative gitignored `local/config.toml`, not silent default models. On this machine canonical text routing is Tensorfold `qwen3.6:35b-a3b` on Boringstack `:11436/v1`; scriptor uses native Ollama `scriptor:v5` on `:11434`. Preserve configured identities when repairing services.
- **First-time real casting recording suites, full integration qualification, model downloads and backend initialization must run detached with durable logs/verdict files; use agent sleep between bounded observations.** Never hold an agent turn while they run, poll in a loop, or repeatedly retry an unchanged failed gate. Warm content-addressed casting recordings make subsequent gates fast.
- Historical frozen-cast QA must use the original byte-identical source prefix from the append ledger when the live source was extended. Verify its original SHA; never update the historical assertion to bless a different text.
- Ruff is pinned in `requirements.txt`: minor-version differences changed `tomllib` import classification between worktree and gate. Qualify with the pinned version; never suppress lint or mix tool versions to claim green.

## Authored instrumental assets

- The deployed YuE2 adapter requires non-empty lyrics. Empty-lyrics instrumental requests must fail locally before a GPU submission; supply real, provenance-bound instrumental assets instead.
- `music_assets.json` binds an authored intro bed and chapter marker by relative path and SHA-256. Missing, escaped or changed assets fail closed. Intro mixing records its source/result hashes and exact frame count, so a resume never mixes the bed twice.
- Authored M4B cache reuse must bind the persistent audio inputs, music manifest, intro receipt and final bytes. Never disable all cache reuse merely because authored music is present.

## Interrupted audio resumes

Bind each lexicon provenance sidecar at the atomic line-WAV write boundary, not after the entire book. Check the engine-declared frame count, not only PCM alignment. An unbound WAV is untrusted and must never be blessed after the fact. Close subprocess pipes in interruption tests after killing and waiting for the child.

## Audiobook re-render must run DETACHED and be slept on

`./run audiobook <title> ...` starts a durable worker (pipeline_pid in `./run audiobook --status`)
running the whole pipeline: characters -> voices_desc -> voices_clone (breeze TTS via arbiter,
~2-3 min PER character x ~29) -> scripts (scriptor attribution) -> audio (yue2 music per song
~8 min EACH + TTS synthesis of ~3000 lines) -> m4b. A full re-render is 1.5-3 HOURS. ALWAYS launch
detached (`nohup ./run audiobook ... &`) and monitor via `./run audiobook --status` +
`output/<project>/audiobook-worker.log`, using the `sleep` tool for LONG intervals (the render
runs independently of the agent turn). NEVER poll it every few minutes inside a turn.

## 35b-via-shim render deadlocks: keep the shim timeout short

The book-reader LLM client has no request timeout of its own, so a hung 35b call through the
11436 structured-output shim (so_shim.py on boringstack) freezes the render worker indefinitely
(CPU 0, no network, log stale). Keep the shim's urllib timeout SHORT (120s, not 300s) so a hung
35b call fails fast and the worker retries. If a render worker shows CPU frozen + no network +
worker log mtime > 6 min stale, it is deadlocked: `kill -9 <pipeline_pid>` and re-run
`./run audiobook ...` — it resumes from cache (voices/scripts/songs already generated).

## Real-integration test files must run detached when the arbiter is busy

`src/hour_runner_test.py` and `src/arbiter_tts_test.py` make real tts-breeze calls through the
arbiter, which runs ONE tts-breeze job at a time. Behind a live audiobook render (40-line batches,
~3-6 min each) they wait many minutes. Never run them inline in an agent turn: launch them in a
new session (`python3 -c "import subprocess;subprocess.Popen([...],start_new_session=True)"`; a
plain `nohup ... &` dies with the turn's process group), log to a file, and sleep. Cancel a stopped
render's orphaned batches (`ArbiterClient().cancel(job_id)`) before qualifying.
