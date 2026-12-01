# Arwen — Development Guide

Architecture, conventions and the exact commands to run before changing
anything. User-facing docs are in [README.md](README.md) and
[SETUP.md](SETUP.md).

## Layout

| File | What it owns |
|---|---|
| `arwen.py` | Entry point: REPL, slash commands, modes, the agent loop |
| `modes.py` | Mode cycle (Shift+Tab), plan approval, permission-question detection |
| `compact.py` | Context auto-compaction: model-written handoff summaries |
| `llm.py` | Providers: Ollama (default & fallback) + 9router; streaming, thinking, model availability |
| `tools.py` / `parsing.py` | Tool registry and implementations / hardened prompt-mode parser |
| `safety.py` | Permission layer: dangerous commands, sensitive paths, secret redaction, plan-mode gating |
| `memory.py` / `skills.py` | Project + user memory / skill system |
| `subagents.py` / `research.py` | Fresh-context child agents / deep-research pipeline |
| `rag.py` / `gpu.py` | ChromaDB RAG / VRAM budget |
| `voice.py` / `listen.py` | Voice out (TTS) / voice in (mic → VAD → STT) |
| `void_bridge.py` | The Void Agent Protocol side; inert outside Void |
| `config.py` | `~/.config/arwen/config.json` (0600) |
| `bench/` / `tests/` | Golden-task bench / unittest suite |
| `persona.md` | Arwen's voice and priorities |
| `ARWEN.md` | Project memory: what the agent reads first when working here |

## Commands

```bash
# Tests (stdlib unittest; pytest is not used)
venv/bin/python -m unittest discover tests

# Bench: verify the task checks are sound, then score
venv/bin/python -m bench.run --verify
venv/bin/python -m bench.run --agent arwen

# Headless one-shot (dangerous actions auto-denied)
venv/bin/python arwen.py --task "fix the failing test" --root DIR --result-json out.json

# Smoke test the REPL without a TTY
printf '/context\n/model\n/quit\n' | venv/bin/python arwen.py
```

Every behaviour change gets a test. The suite asserts the safety guardrails
(protected paths, plan mode, dangerous commands, the self-edit grant), so
weakening `safety.py` turns it red.

## Model handling (important)

Arwen owns her model; the editor never does.

- Precedence: `ARWEN_MODEL` → saved `~/.config/arwen/config.json` → built-in
  suggestion (`llm.DEFAULT_MODEL`).
- `llm.model_available(model)` is the single source of truth: an Ollama model
  must be installed (a bare id matches `:latest`); a 9router model needs a
  key. It never raises.
- **No model is a normal state.** `arwen.current_model()` returns an empty id
  when nothing is runnable, and the Void bridge reports
  `{"name": "", "local": false}`. Void then shows `no model` and withholds
  buffer text. `chat()`/`btw_chat()` refuse a turn with one clear message
  instead of calling the provider.
- `check_providers()` runs at startup. It never exits on a missing model; it
  falls back to the built-in suggestion only if **that** model is actually
  installed, and otherwise leaves the session with no model.
- `/model` invalidates the cached availability check (`arwen._invalidate_model_check()`)
  and tells you if the new model cannot run.
- When adding a provider, implement `model_available` and make it conservative
  (false on any doubt) — a false positive sends buffer text to nothing.

## Privacy rules (non-negotiable)

- No telemetry, analytics, crash reporting or phone-home. The only network
  calls are ones the user asked for: Ollama, web search/fetch, and 9router if
  configured.
- Anything that stores user content stays under `~/.config/arwen/` or
  `~/.cache/arwen/`, owner-only (0600 files, 0700 dirs), capped and pruned.
- Secrets are redacted before storage; never echo a key.
- Cloud models are opt-in. Say when content leaves the machine.
- Tests for privacy behaviour are part of the suite; new features follow it.

## Dependencies

The main venv stays lean. New packages need a justification here first.

- `kokoro-onnx` (pinned): local TTS voice out. Lazy import, so a voice-less
  install still runs.
- `onnx-asr` (pinned): local voice in (Parakeet + Silero VAD), pure wheels on
  Python 3.14.
- `soundfile`: wav read/write for voice tools and tests.
- `chatterbox-tts` (0.1.7): the optional studio voice tier. **Never installed
  in the main venv** (multi-GB with CUDA torch); it runs as a worker
  subprocess in its own scratch venv.
- `requests`, `rich`, `prompt_toolkit`, `duckduckgo-search`, `chromadb`,
  `sentence-transformers`, `lxml` are the base runtime.

## Conventions

- Ollama at `ARWEN_OLLAMA_URL` (default `localhost:11434`). Send the same
  `num_ctx` on every call.
- Reasoning: `/think off|low|medium|high`, default high.
- Auto-compaction summarizes older turns at `compact_at × num_ctx` (default
  0.55); `/compact` forces it. Compaction targets a low-water mark, carries
  the previous summary forward, and keeps the plan + work log in the system
  prompt. `max_tool_rounds` (96) is only a hard safety cap.
- The thinking budget is capped at `num_ctx − compact_at×num_ctx`, so prompt
  plus generation always fit.
- Long output follows the terminal width (the rail is not capped at 100
  columns).
- No numbers without a measurement from the machine that ran it.
- Commit conventionally: `feat:`, `fix:`, `docs:`, `chore:`, `test:`.

## Contributing

1. Fork, branch, and make the change with a test.
2. `venv/bin/python -m unittest discover tests` and
   `venv/bin/python -m bench.run --verify` must pass.
3. Update the relevant docs: README/SETUP for behaviour users see,
   DEVELOPMENT for architecture, `CHANGELOG.md` for the history.
4. Open a pull request. Security issues: see [SECURITY.md](SECURITY.md), not
   a public issue.

## License

Apache-2.0. By contributing you agree your work is licensed under it.
