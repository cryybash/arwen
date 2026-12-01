# Arwen — Roadmap

The original plan (BARRY_V2.md, preserved in git history at `90b58ba`) was phased work toward a
voiced, multi-agent assistant. The v3 rebuild kept the destination, changed the vehicle: the swarm
crew is gone, one deep-reasoning agent took its place. This file tracks what was planned, what
survived, and what's next — so a future session can pick up any item and build it without
re-research.

Status legend: ✅ done in v3 · 🔶 partially done / done differently · ⬜ not built · ❌ dropped with the swarm

---

## The original phase plan (BARRY_V2 §16)

| Phase | Original scope | Status in Arwen v3 |
|---|---|---|
| 0 — Audit & baseline | Headless runner, bench/ golden tasks, measured VRAM/tokens/s numbers | ✅ bench + headless runner live (`arwen --task`); numbers in §15b of the old doc |
| 1 — Blackboard core | Board, event log, views, scheduler, policy | ❌ gutted; its **policy** survives as `safety.py`, its parser as `parsing.py` |
| 2 — Crew & front | Dispatcher/Scout/Builder/Verifier, /btw mid-run, /crew, /board | ❌ gutted; the single loop beat it on the bench per the doc's own survival rule |
| 3 — Context engine | Repo map, notes, multi-root, checkpoints, web pipeline, read-before-write, syntax gate | 🔶 pieces exist (memory, edit_file) — details below |
| 4 — TUI | Textual vs prompt_toolkit prototype, panes, status bar, diff review | ⬜ not built |
| 5 — Voice | Full voice pipeline (design preserved below) | 🔶 voice **out** shipped (`voice.py`: Kokoro live, `/voice`, rewriter, streaming, barge-in); the **ears** shipped (`listen.py`: VAD → Parakeet STT → fixer); **expression shipped** (speech director → per-sentence emotion; studio tier = Chatterbox-Turbo on CUDA behind `GpuBudget` in `gpu.py`, measured RTF 0.12 flat across exaggeration 0.2→0.7); **audition round 2 decided: studio_heart** |
| 6 — Evaluate & polish | Re-bench, dogfood, remove dead code | 🔶 continuous; the rebuild itself was the great polish |

---

## The original features, item by item

### Voice (§10) — the flagship remaining plan

The original design, preserved in full so the next session can build it without re-deriving:

```
mic → VAD/endpointing → STT (CPU) → transcript fixer → Arwen (same path as typing)
Arwen reply → spoken-form rewriter → sentence chunker → TTS → speakers
```

- **Audio in its own process**, connected by queues — never blocks the UI or the LLM stream.
  Nothing recorded to disk unless `/voice debug` is on.
- **Input modes**: push-to-talk toggle (default) and optional wake phrase ("Hey Arwen").
  openWakeWord with a custom phrase evaluated first; fallback is VAD + an STT keyword gate.
- **Endpointing**: Silero VAD (ONNX, runs on installed onnxruntime) with a tunable silence
  threshold (default 900 ms) so you aren't cut off mid-thought.
- **STT**: Parakeet TDT 0.6B v3 on CPU through ONNX (sherpa-onnx vs onnx-asr — pick by what has
  3.14 wheels and works). Fallback: faster-whisper large-v3-turbo. No NeMo.
- **Transcript fixer**: fuzzy-matches against a glossary built from the repo map and user memory
  ("agent dot pie" → `agent.py`, "jay double-u tee" → JWT). The corrected transcript is shown
  before anything destructive runs.
- **TTS tiers**: Live = **Kokoro-82M** (`bench/measure_tts.py` already measures it — Phase 0 prep
  was done). Studio = Chatterbox-Turbo or Qwen3-TTS. A **GpuBudget** module (nvidia-smi +
  Ollama `/api/ps`) knows what's loaded, refuses loads that don't fit, and offers `/profile`
  `code-heavy` (big context, Kokoro) vs `voice-first` (smaller context, studio voice).
- **Expression/emotion (user priority, added 2026-11-27 — BUILT 2026-11-27)**: monotone
  speech breaks immersion; she needs ChatGPT/Claude-voice-like expression. Decision made:
  the studio tier is **Chatterbox-Turbo on CUDA** (measured on this machine: RTF 0.132,
  now re-measured with the emotion sweep: **RTF flat ~0.12 across exaggeration 0.2→0.7
  and all 7 presets — emotion is free on CUDA**; first sentence 0.25–0.53 s; ~4 GB VRAM;
  CPU is too slow at RTF 1.06). The rules-first **speech director** (`voice.direct_emotion`)
  tags each spoken sentence with one of 7 emotions and maps them to pace/pause for Kokoro
  and exaggeration/cfg_weight for Chatterbox — **wired**: the Speaker queue carries
  `(sentence, emotion)`, Kokoro gets KOKORO_PACE atempo + PAUSE_AFTER silence in the
  player stream, `voice.ChatterboxEngine` implements the studio tier behind the same
  interface, and `gpu.py` (`GpuBudget`, nvidia-smi + Ollama `/api/ps`) refuses the studio
  load under ~6 GB free so voice never breaks chat (`/voice studio|kokoro` toggles).
  **Decided (2026-11-27, by ear)**: audition round 2 — the user picked
  **studio_heart**: the live default is Chatterbox-Turbo on CUDA cloning our own
  synthetic Kokoro heart clip (ref in `~/.config/arwen/voice-refs/`, 0600), spoken
  through a scratch-venv worker subprocess so Arwen's own venv never carries torch;
  `/voice kokoro` swaps back to the light engine any time.
- **Voice direction (user's revision, 2026-11-27)**: **one** voice keeps the FRIDAY spirit —
  crisp, warm, steady mid pace, no theatrics — and it's the default. The rest of the cast is
  a set of **unique** personas, all unmistakably feminine, beautiful, and sultry. The
  audition shortlists only female voices; the default is picked by the user's ear, the other
  cast voices stay available for mood/experiment (`/voice <name>`). Blends of two stock
  Kokoro style vectors count as unique voices. Cloning only from a reference clip the user
  has rights to; never the film actress. Current cast + audition tooling: `bench/voice_cast.py`.
- **The user's pick (2026-11-27, by ear)**: favorites are **heart** (warm, expressive,
  en-us, speed 1.0) and **lily** (British, light and clear, en-gb, speed 0.95), stored in
  `~/.config/arwen/voice.json` (0600) with the full engine spec per voice. **heart is the
  default**; the user wants to swap between them whenever they like — the voice build must
  include a `/voice <name>` command that switches live among `favorites` and persists the
  choice. lily keeps the FRIDAY-spirit slot open: if the user wants the crisp anchor voice
  instead, it's one audition run away.
- **`voice audition`**: renders the same five lines (status, bad news, long explanation,
  question, joke) with every installed engine/voice, plays them labelled A/B/C, blind mode,
  saves the pick. The voice is chosen by the user's ear — pause the build for that.
- Speech behaviour (user revision, 2026-11-27): she **reads the whole reply aloud —
  every last word, no cap** ("the rest is on screen" is gone; the cap survives only as
  an explicit `spoken_form(text, max_sentences=N)` option). She still never reads code,
  diffs, tracebacks, long paths or tables aloud — those become "the code/diff is on
  screen" because raw code as speech is noise; say the word if even that should go.
- Rewriter is rules-first; synthesis starts at the first complete sentence; TTS is
  pre-warmed at startup. Target: **under 1.5 s from end of speech to first audio**.
- **Barge-in** stops playback and cancels generation on request; config flag, headphones default
  (no echo cancellation).
- **Voice commands**: "Arwen, stop" · "show the plan" · "look up …" · "by the way …".
- **Safety**: destructive actions and `/selfedit` can never be confirmed by voice — typed keys
  only (already enforced in `safety.py`'s spirit; keep it true for voice).

### /btw while the run works (§7) — live input

The v2 app kept the input line live during runs (`patch_stdout` + asyncio), so `/btw` worked
mid-task. v3's REPL is synchronous — `/btw` works between turns, and Ctrl+C aborts a turn.
**The async-input capability was real and is worth porting**: run the agent turn in a worker
(thread or asyncio) so the prompt stays live, `/btw` jumps an interactive-priority queue, and it
never writes to the task state.

### Context engine (§9) — the parts not yet rebuilt

- **Auto-compaction** ✅: `compact.py` summarizes older turns into a model-written handoff
  at `compact_at` × `num_ctx`, keeps recent turns verbatim without splitting tool calls,
  and `/compact` forces it. The round cap is now a compact-and-continue pause with a high
  safety ceiling.
- **Repo map** 🔶: files + symbols with signatures, ranked by relevance, cached by mtime.
  Python is free via stdlib `ast`; multi-language needs universal-ctags (`sudo pacman -S ctags`)
  or tree-sitter (check 3.14 wheels). The v2 doc deferred this decision to the user.
- **Run notes** 🔶: end-of-task notes appended to a project notes file, retrieved by keyword /
  RAG next task. v3's scratchpad covers the *in-task* case; the cross-task project notes
  partially exist via `remember(scope=project)` but there's no end-of-task auto-append.
- **Multi-root** ⬜: `/roots`, `/grant <path> [ro]` — grant extra directories read or write.
  v3's `safety.py` already has the roots concept; it just has no user command to extend it.
- **Checkpoints / /undo / /rewind** ⬜: before the first edit of a run, snapshot affected files
  into a shadow git repo under `~/.cache/arwen/checkpoints/<root-hash>/` using `GIT_DIR` +
  `GIT_WORK_TREE` — **your project's history is never touched**. `/undo` reverts the last step,
  `/rewind <n>` goes further.
- **Read-before-write** ⬜: the harness refuses to edit a file the model hasn't read this run.
- **Syntax gate beyond Python** ⬜: `node --check` / `tsc --noEmit` / `cargo check` / `go vet`
  when available, before an edit lands.

### Web pipeline hardening (§8)

v3 has raw `web_search`/`web_fetch` and the deep-research pipeline. The original spec adds:

- A `SearchBackend` interface with **self-hosted SearXNG as an automatic fallback** when ddgs
  errors or is rate-limited.
- **Budgets**: ≤6 searches and ≤8 fetches per task (research subagents approximate this by
  instruction, not enforcement).
- **Disk cache** under `~/.cache/arwen/web/` with 7-day TTL (1 day for "latest"/"version"
  queries).
- **Privacy filter on queries**: deterministic rejection of queries containing paths, file
  contents, code longer than an identifier, or anything matching the secrets scan. Every query
  visible in the UI.
- **Extraction**: trafilatura evaluated against lxml on a 10-page test; adopt only if it clearly
  wins.

### TUI (§11) — ⬜ not built

Prototype the same small app in **Textual** (real panes) vs full-screen **prompt_toolkit
Application** (zero new dependencies), pick by responsiveness, SSH/tmux behaviour, and code size.
Panes: conversation with collapsed tool lines, a status/timeline panel, scratchpad view.
Status bar: model & mode, thinking level, VRAM used/total, context used, voice profile, mic
state. **Diff review** with accept/reject/edit keys for `ask`-level actions.

### Self-hosting (§12) — 🔶 ongoing

The goal: Arwen develops herself. `/selfedit` made this real (typed grant, snapshot rollback,
test-suite-as-constitution — see README). Dogfood backlog: each new feature gets built *by*
Arwen under a grant where practical, keeping her guardrail tests green.

---

## v3 additions that were never in the v2 plan

These exist now and should be kept in mind as the base:

- **9router provider integration** with automatic local fallback, upstream-error surfacing, and
  the one-time privacy notice. 15 working models on the user's key at the time of writing.
- **Reasoning levels** (`/think`) with level-scaled thinking budgets, Qwen3 sampling recipe,
  `keep_alive` warm model, and the **task scratchpad** — reasoning that survives context
  trimming.
- **Skills system** with import, shadowing, and the `load_skill` protocol.
- **Deep research mode** with fresh-context research subagents and cited reports.
- **Modes** (chat/plan/build/research) with the plan-mode read-only gate.
- **Self-edit grants** (see above).

## New seeds worth a brainstorm (not from the original plan)

- **Vision**: the default model has a vision projector — a `read_image` tool (Ollama accepts
  images in messages) would let her read screenshots, diagrams and error photos.
- **`/compact`** ✅ shipped as auto-compaction plus the manual command — structured
  handoff summary of older turns, recent history kept verbatim (see Context engine above).
- **Per-provider think mapping**: router models ignore `think`; map levels to their native
  reasoning params where known.
- **Background tasks**: long shell commands run with a callback while the prompt stays live —
  pairs with the async-input port above.
- **Bench refresh**: some bench tasks reference retired upstreams; refresh fixtures against
  v3 behavior before trusting trend lines.

---

## What was dropped with the swarm (and why it stays dropped)

The crew (Dispatcher/Controller/Scout/Builder/Verifier), the blackboard, views, the scheduler,
`/crew`, `/board`, per-role models. The v2 doc's own survival rule: the swarm had to match or
beat the single loop on the bench to live. It didn't — and the single loop, strengthened with
v3's scratchpad, modes, and verification gates, covers the same failure modes the crew existed
to solve (drift, false "done", context flooding) at a fraction of the moving parts. Revisit
only if a measured bench shows the single loop failing a task class the crew handled.
