# ARWEN.md — project memory for this repo

This file is what Arwen (and any agent) reads first when working in this repo. User docs are in README.md.

**New session?** Read `DEVELOPMENT.md` after this file — architecture, conventions and the exact verification commands. Plans and history: `ROADMAP.md`, `CHANGELOG.md`.

## Commands
- Run: `arwen` (global) or `venv/bin/python arwen.py`; the launcher is `./arwen`
- Python: venv is 3.14 (`venv/bin/python`)
- Tests: `venv/bin/python -m unittest discover tests` (stdlib unittest; pytest is not installed)
- Bench: `venv/bin/python -m bench.run --verify` (checks are sound), `venv/bin/python -m bench.run --agent arwen` (score)
- Headless: `venv/bin/python arwen.py --task "..." --root <dir> --result-json out.json` (dangerous actions auto-denied)
- Smoke: `printf '/context\n/model\n/quit\n' | venv/bin/python arwen.py`

## Layout
- `arwen.py` entry point: REPL, slash commands, modes, agent loop
- `modes.py` mode cycle (Shift+Tab), plan approval, permission-question detection
- `compact.py` context auto-compaction: model-written handoff summary of older turns
- `llm.py` providers: Ollama (default & fallback) + 9router (OpenAI-compatible, opt-in)
- `tools.py` tool registry + implementations; `parsing.py` hardened prompt-mode tool parser
- `safety.py` permission layer (dangerous commands, sensitive paths, secret redaction, plan-mode gating)
- `memory.py` project (ARWEN.md) + user memory; `skills.py` skill system; `skills/` built-in skills
- `subagents.py` fresh-context child agents; `research.py` deep-research pipeline
- `rag.py` ChromaDB RAG; `gpu.py` VRAM budget (GpuBudget); `bench/` golden tasks + runner; `tests/` unittest suite
- `persona.md` Arwen's voice; `config.py` ~/.config/arwen/config.json handling
- `voice.py` voice out (spoken replies); `listen.py` voice in (mic → VAD → STT → fixer)
- `DEVELOPMENT.md` architecture & contributing · `ROADMAP.md` future plans · `CHANGELOG.md` history

## Self-editing this repo
- Writes to her own source need a typed grant: `/selfedit <what & why>` (clean git tree required; snapshot recorded).
- While granted: edit, then run `venv/bin/python -m unittest discover tests` after each substantive change — the suite asserts her guardrails, so it is the gate. Commit conventionally at the end.
- `/selfedit off` revokes; `/selfedit rollback` hard-resets to the snapshot. `/clear` also revokes.

## Conventions
- Ollama at `ARWEN_OLLAMA_URL` (default localhost:11434). Always send the same `num_ctx` on every call.
- The built-in suggestion `qwen36-35b-a3b-heretic:latest` is used only when it is actually installed; otherwise Arwen runs with no model until `/model` picks one. 9router models are opt-in via `/model` after `/9router key`.
- Reasoning: `/think off|low|medium|high`, default high (thinking budget scales with the level).
- Context: auto-compaction summarizes older turns at `compact_at` × `num_ctx` (default 0.55);
  `/compact` forces it. Compaction targets a low-water mark (~45% of the window), caps the
  retained tail, carries the previous summary forward, and keeps the plan + work log in the
  system prompt so it cannot lose the task. `max_tool_rounds` (default 96) is only a hard
  safety cap — a long turn gets a continue note every 24 tool rounds and keeps going instead
  of stopping. Task state is saved per directory (`~/.cache/arwen`, 0600, 24 h) → `/resume`.
- The thinking budget is capped at `num_ctx − compact_at×num_ctx`, so prompt + generation
  always fit; raising `num_ctx` (`ARWEN_NUM_CTX`) also raises the room for thought.
- Long output follows the live terminal width (the rail is not capped at 100 columns).
- Few dependencies: justify any new package here before adding it.
  - `kokoro-onnx` (0.4.7, pinned): the voice-out engine — local TTS, no network. Pulls in
    `misaki`/`phonemizer-fork`/`espeakng-loader` for phonemes. Voice is an opt-in feature;
    the import is lazy, so a voice-less install still runs.
  - `onnx-asr` (0.12.0): voice-in — loads Parakeet TDT 0.6B v3 (int8) and the Silero VAD
    weights from Hugging Face once at setup; runtime is fully local. Also pure wheels on
    Python 3.14, unlike sherpa-onnx/faster-whisper.
  - `soundfile`: wav read/write in the voice tools and tests (ear tests play a rendered
    sample through the pipeline).
  - `chatterbox-tts` (0.1.7, **scratch venv permanently**): the studio voice engine —
    Chatterbox-Turbo, real emotion control. **Never installed in the main venv** (with
    CUDA torch it's multi-GB, and the main venv stays lean): the live path runs it as a
    worker subprocess under `~/.cache/arwen/scratch-tts/venv/bin/python`
    (`voice.ChatterboxEngine` → `voice.py --chatterbox-worker`), so an import test in
    Arwen's own venv can never load the studio tier. CPU is RTF 1.06 — CUDA only.
- `gpu.py` (GpuBudget) is stdlib only: nvidia-smi + Ollama `/api/ps` decide whether the
  card can afford the studio engine; voice never breaks chat.
- No telemetry, no phone-home. Anything that stores user content stays local, owner-only (0600/0700).
- No numbers without a measurement from this machine.
