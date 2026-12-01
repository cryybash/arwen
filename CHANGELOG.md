# Changelog

The story of this project: a local agent named Barry, a multi-agent experiment, and the
rebuild into **Arwen** — one deep-reasoning agent. Dates are commit dates; the full history
is in git.

## [3.6.2] — 2026-12-01 — Bring your own model (no model is a normal state)

Arwen ships no model and never downloads one. The model belongs to her own
config, so it can be changed without touching the editor, and every install
runs whatever local model it has.

- **No model is a normal state.** If Ollama is down, nothing is installed, or
  the saved model was removed, Arwen still starts: one clear message, no
  startup exit, and turns refuse with the fix (`ollama pull`, `/model`)
  instead of failing provider call after provider call. `/model default`
  falls back only to a model that is actually installed.
- **`llm.model_available()`** is the single conservative check: an Ollama
  model must be in `/api/tags` (a bare id matches `:latest`); a 9router model
  needs a key. Never raises.
- **The Void bridge reports an empty model** (`{"name": "", "local": false}`)
  when nothing is runnable, so Void shows `no model`, withholds buffer text,
  and starts the mirror again the moment a model appears. An empty Ollama id
  is never reported as local.
- **`/model` says when the new choice cannot run**, and the banner/toolbar
  show `none — /model to pick one` instead of naming a missing model.
- **Docs:** README, SETUP and DEVELOPMENT now lead with bringing your own
  model, how to run without one, and the availability contract; SECURITY.md,
  LICENSE (Apache-2.0) and NOTICE added for the public repository.

## [3.6.1] — 2026-11-29 — Long tasks stop compacting themselves to death

From real use: a 25-tool C++ build compacted ten times, lost its plan, re-read
the same four headers, and then ended the turn with an empty reply. The window
was not the only problem — the harness was causing the spiral.

**Compaction lands well below the trigger.** It used to keep up to 4k tokens
verbatim plus a summary, which put a 20k window back at ~10.1k against an 11.3k
trigger: one file read re-crossed it. It now targets ~45% of `num_ctx`, caps the
retained tail by tokens (trimming an oversized newest result), and only lets the
cooldown delay a pass while there is still room. Summarizer chunks are sized in
the real window too, so the summarizer stops overflowing and returning empty
(the old "model summary failed; deterministic digest used").

**A summary is refined, not re-compressed.** The previous compaction note is
handed to the summarizer as material to update, and carried into the
deterministic fallback — which is now structured (goal, exact paths, commands,
errors) instead of a blind transcript clip. Repeated compactions no longer
erode the thread.

**The plan and a work log live in the system prompt.** `update_plan` used to
exist only as a tool result, which compaction summarizes away — the plan died
with the first pass. The current plan is now injected every call, alongside a
capped work log (files created/edited, commands run and whether they failed,
files read). A restart keeps them: task state is saved per directory in
`~/.cache/arwen` (0600, 24 h TTL) and restored with `/resume`.

**The turn ends when the task is done, not when a reply has no tool call.**
Build/auto turns with pending plan steps get a continue note (up to six, with
the unfinished steps listed). Empty replies retry three times instead of once,
and a stranger empty reply returns the last real text rather than nothing.
Three reads of the same path in one turn triggers a re-anchor note.

**Generation fits the window.** The thinking budget is now capped at
`num_ctx − compact_at×num_ctx`, so an 11k prompt plus a 14k thinking budget can
no longer overflow 20k and come back context-shifted or empty.

**A dropped model call is not a finished task.** `LLMError` retries twice (2 s
apart) before the turn is given up.

Measured on the failing shape (a 13k-char header read every round at 20k ctx):
compactions per 12 rounds fell from ~5 (thrashing, sometimes back-to-back) to 2
at 32k ctx, and the context never crosses the budget before a call.

Tests: **245 OK** (`tests/test_task_state.py` added: plan/work-log injection,
persistence, and the stop guards).

## [3.6.0] — 2026-11-29 — Auto mode, one-key modes, research that remembers

Three fixes from real use: stopping to ask mid-task, clunky mode switching, and — the bad
one — losing all research context when switching from research to plan.

**Auto mode (`/mode auto`, `/auto`).** A task now runs to completion without stopping for
approval.
- Normal confirmations (dangerous shell, writes outside the root, package installs,
  `git reset --hard`, …) are auto-approved; each one still appears on the rail as
  `auto-approved: <reason>` and in `STATS["auto_approved"]`.
- A narrowed **hard floor** still stops for y/N: disk formatting, `dd`/writes to block
  devices, deleting `/`, `~`, `/*` or `.`, recursive chmod/chown of `/`, shutdown/reboot,
  network teardown, and sensitive files (`.ssh`, `.env`, keys). Editing her own source
  still needs the typed `/selfedit` grant. The precedence lives in `safety.check()`; the
  suite asserts all of it.
- If her final reply is a permission question ("Would you like me to…", "Shall I…"), the
  harness treats it as an unfinished turn and nudges her to choose and continue (twice,
  so a genuinely blocked question can still end the turn).

**Intuitive mode switching.**
- **Shift+Tab cycles** chat → research → plan → build → auto from the prompt; the mode
  badge and toolbar update in place. `/plan`, `/build`, `/research`, `/auto`, `/chat`
  switch directly, and can carry a task (`/plan design the renderer` switches and runs).
  `/plan show` keeps the old "current plan" display; `/auto off` returns to chat.
- Small mode-semantics module (`modes.py`) is the single source of truth for the cycle,
  approval words and permission-question detection.
- Plan mode still announces itself and approval ("build it", `/approve`) flips to build.

**Research context survives mode switches (the black-hole bug).** Research mode used to
run a separate pipeline that never touched `conversation`, so a later plan turn had no
idea what had been researched and drifted to unrelated memory (the previous project).
Now:
- the research question and a full report (capped at 14k chars, with the file path) are
  appended to the main conversation; the scratchpad records the report path;
- the conversation so far is passed into the research pipeline as project context, so
  sub-questions stay anchored too;
- a **session focus** line (the user's first task) is re-injected into every system
  prompt, with an explicit rule that project/user memory is background and must never
  outrank the current task.

Tests: **232 OK** (`tests/test_modes.py` added; `test_safety` covers the auto-mode floor;
`test_agents` covers research context/digest). `--verify` still 15/15.

## [3.5.3] — 2026-11-28 — Long tasks compact instead of stopping

Two fixes from real use: a long task stalled ("tool call limit"), and the REPL kept the
width of a half-screen pane after the split was closed.

**Auto-compaction (`compact.py`, new).** The conversation is no longer trimmed by
silently dropping message pairs.
- At `compact_at` × `num_ctx` (default **55%**) the older part of the conversation is
  replaced by a **model-written handoff summary** — goal and constraints, files changed,
  commands and results, decisions, key facts, open work — while the newest turns stay
  verbatim. It runs before each model call, so the turn keeps going instead of hitting a
  context wall.
- The cut is tool-safe: the retained tail never starts on a `tool` result, so a tool call
  is never separated from its output for either provider.
- The summarizer runs with no tools and thinking off. Transcripts too large for one call
  are summarized in chunks and merged; the result is capped (6k chars). If the model
  can't summarize, a deterministic digest is used — compaction never ends a task.
- **Long turns continue:** the old 24-round hard stop is gone. Every 24 tool rounds she gets
  a short "continue where you left off" note and keeps going; auto-compaction handles the
  context whenever the window fills. `max_tool_rounds` (default **96**) is only a
  runaway-loop safety cap; at the cap she gets one no-tools call to report what changed,
  what was verified, and what remains.
- **Self-imposed tool budgets are caught:** if the model still ends with text like "I
  reached my 15-tool-call limit", the harness recognizes it once and replies that no fixed
  budget exists, then continues the task.
- **`/compact`** forces it on demand; `/context` shows usage, the compact budget, auto
  state and how many compactions ran. Config: `auto_compact`, `compact_at`,
  `max_tool_rounds` (env `ARWEN_AUTO_COMPACT`, `ARWEN_COMPACT_AT`,
  `ARWEN_MAX_TOOL_ROUNDS`).
- Measured live on this machine (local 35B): a 10,110-token conversation compacted to
  ~2,000 tokens in **24.2 s warm** (50.4 s including the first model load), and the summary
  preserved the failing tests, the exact `expected 200 got 401` error and the intended
  `<` → `<=` fix.

**Rail width follows the terminal.** `arwen_ui.Rail.width` had a 100-column ceiling, so
after closing a split and widening the window her replies stayed ~98 columns wide with
empty space on the right. The ceiling is gone; prose now wraps to the live terminal width
(word-wrapped, with a 30-column floor for tiny panes). The logo keeps its intentional
78-column art width.

Tests: **211 OK** (`tests/test_compact.py` added; `test_ui` covers live rail width).
Bench fixtures still verify.

## [3.5.2] — 2026-11-28 — Three skins, and F9 that actually records

**Looks.** `arwen_ui.py` is now a skin system, one skin per desktop theme (palettes
from `~/dotfiles/themes/<name>/kitty.conf`); "Evenstar" is retired.
- **stardrift**: a routed circuit board. Her name is etched on an IC (pin-1 dot, gold
  pins), and Manhattan traces with rounded corners fan out to vias without crossing
  (a blocked step ends the trace in a via). One net carries a live signal in mint,
  with silkscreen labels and mounting holes. Rail: `◉─` tool pads, `╎` results, a
  `└──[ … ]` net-label footer, a logic-analyzer spinner ("routing").
- **widow**: black and red. A corner web of spokes and sagging rings, dew glints, a
  caught fly, a widow hanging by her thread (red `▀/▄` hourglass) and a red block
  cursor after her name. Heavy `┃` rail, `◆` tools, `❯` prompt ("weaving").
- **fernlight**: sage and honey. Procedural fronds (curving stem, tapering pinnae),
  a fiddlehead, moss, blossoms and fireflies. `❧` tools and prompt ("growing").
- `/theme` lists the skins with swatches; `/theme <name>|auto|next` switches live
  and is saved (`config.json` `theme`, env `ARWEN_THEME`). `auto` (the default)
  follows `~/.local/state/theme/current` when it names one of the three.
- Glyphs were checked against JetBrainsMono NF, with DejaVu Mono as the fallback
  (`⧗` and `⏚` were skipped: no installed mono font has them).

**Ears.** Diagnosed on the user's own voice, recorded live:
- **F9 never recorded in wake mode**: it toggled the wake listener *off* ("Nothing
  captured") and left her deaf. It's now always push-to-talk: the wake listener
  pauses while you hold the turn and resumes after (`_ptt_toggle`, shared with Void).
- **The doorbell held the mic up to 15 s** after a REPL started, so the REPL's ears
  and F9 hit "device busy". `wait_or_yield` now polls once a second; a measured
  handoff took 0.9 s.
- **Clipped onsets**: VAD latency ate the "A" ("Rwin, what time is it?"). Pre-roll
  went from 300 to 500 ms, and "rwin/rwen/rwand/rwyn/arwand/arwan" are now wake aliases.
- **Busy/unplugged pinned mic** falls back to the shared PipeWire route, but only if
  that route delivers audio within 1.5 s. While another process holds the raw device,
  PipeWire blocks forever with zero samples (measured), so the fallback raises the
  original error and the retry loop takes over.
- **`/mic [secs]`**: a live level meter through her real capture path. It reports the
  device, the noise floor against the loudest moment, the peak speech probability and
  what she heard, with a verdict such as "flat noise only — muted, boom up, or wrong
  mic". The audio stays in memory only.

Tests: 189 OK (tests/test_ui.py added; test_listen and test_wake_daemon extended);
bench.run --verify OK.

## [3.5.1] — 2026-11-27 — The ears actually hear now

Debug session: "my voice isn't showing up to Arwen." Three stacked causes, all fixed.

- **Wake word is "Arwen" only** (the "Gwen" defaults and UI strings are gone) — config,
  code defaults, UI, docs, tests.
- **Silero VAD context bug**: `SileroVadStream.reset()` seeded a 64-zero context; the
  official v5 wrapper starts EMPTY. The prefix poisons the LSTM state — real speech
  maxed at 0.106 prob vs 0.305 empty-init on the same audio. Fixed; tests pass.
- **Mic routing**: the JLab GO Talk delivers clean speech via direct ALSA
  (`plughw:CARD=Talk`) but rumble/DC-garbage through the PipeWire route bare `arecord`
  was using (simultaneous dual-route captures of the same utterance: perfect Parakeet
  transcript via ALSA, rumble via PipeWire). New `voice.json` key `input_device` pins
  the ears to an ALSA pcm (`ArecordSource(device=...)`, wired in arwen.py).
- Verified end-to-end on real user speech: VAD max 0.997, Parakeet
  "Arwen, this is a voice test. One, two, three, four, five.", wake gate fired and
  dispatched the command.
- **The doorbell** (`wake_daemon.py`, new): 24/7 systemd user service
  (`arwen-wake.service`, Restart=always). Listens with the same ears; on "Arwen …" it
  opens a kitty window running the full REPL with the spoken command as her first
  turn (`ARWEN_WAKE_COMMAND`), stands down while the REPL owns the mic, and resumes
  when it exits. A bare "Arwen" → she greets by voice and takes one ungated spoken
  reply (`Ears.arm_next`). Warns in the journal when the mic delivers 5 empty
  transcripts in a row (the flaky-hardware tell). `voice.json` `activation` is now
  `wake`. Local-only, journal logs carry metadata only.

## [3.5.0] — 2026-11-27 — Expression (she isn't monotone anymore)

Slice three of the voice pipeline is live: the **speech director** + the **studio tier**.

- The speech director (`voice.direct_emotion`, rules-first) tags every spoken sentence
  with one of 7 emotions — warm · excited · sympathetic · curious · pondering · brisk ·
  serious — and the Speaker queue carries `(sentence, emotion)`.
- Kokoro gets **pacing-only emotion** now: KOKORO_PACE scales the `ffmpeg atempo` chain
  per sentence and PAUSE_AFTER silence is appended into the player stream (an excited
  sentence is faster with a short beat after it; a pondering one is slower with a long
  breath).
- **Studio tier** = Chatterbox-Turbo on CUDA behind the same engine interface
  (`voice.ChatterboxEngine`): real emotion via CHATTERBOX_EMOTION → exaggeration/cfg_weight,
  voice identity = a reference wav cloned **only from clips we render ourselves**.
- **GpuBudget** (`gpu.py`, new flat module, stdlib-only): nvidia-smi + Ollama `/api/ps`
  decide whether the card can afford the studio engine (~6 GB reserve over its measured
  ~4 GB); the Speaker falls back to Kokoro + pacing automatically — voice never breaks
  chat. `Speaker.close()` releases VRAM back to Ollama.
- Measured (bench, this machine, CUDA): **RTF flat ~0.12 across exaggeration 0.2→0.7 and
  all 7 emotion presets — emotion control is free**; load 3.3 s, first sentence
  0.25–0.53 s, peak ~4 GB. On CPU it's RTF 1.06 — CUDA is mandatory for the studio path.
- `/voice studio|kokoro` toggles the engine (saved); `/voice status` shows it plus the
  fallback reason if the studio tier was refused.
- Chatterbox gotchas shimmed once in `voice.shim_chatterbox` (bench + runtime share it):
  norm_loudness's np.float64 gain promotes the wav to float64 under NEP 50 and the fp32
  model dies downstream; torchaudio 2.11 needs torchcodec for .save() so the bench uses
  soundfile; perth's watermarker needs setuptools<81 (pkg_resources) in the scratch venv.
- Audition round 2, **picked by ear: `studio_heart`** — the live default is now the
  studio engine (voice.json: engine chatterbox-turbo, heart ref in
  `~/.config/arwen/voice-refs/`, 0600); five candidates were rendered to
  `~/.cache/arwen/scratch-tts/samples/audition2/` (flat Kokoro heart/lily vs studio
  heart/lily/stock), player + pick flow in `bench/audition2.py`.
- **The studio path made live**: ChatterboxEngine now runs the model as a persistent
  worker subprocess under the scratch venv's python (`voice.py --chatterbox-worker`,
  JSON lines in / float32 frames out) — the main venv never installs torch, and an
  import in Arwen's venv can no longer decide the studio tier. Two worker gotchas
  found by live smoke: chatterbox prints banners ("loaded PerthNet …", "S3 Token →
  Mel Inference…") to **stdout** — the worker dup2s fd 1 onto stderr and speaks the
  protocol on a saved fd; and the engine skips stray pre-READY lines. The engine
  pre-warms at REPL start (`/voice on`, `/voice studio`) so the ~15-25 s torch import +
  load never lands on the first spoken reply, a mid-session worker death swaps cleanly
  to Kokoro for the rest of the session, and `/voice kokoro` releases the VRAM.
- Tests: 141 green (was 132) — adds the studio-worker protocol (fake worker process,
  no torch), ref plumbing, prewarm, refusal and death paths.

## [3.4.0] — 2026-11-27 — The ears (voice input)

Slice two of the voice pipeline is live: **mic → Silero VAD → Parakeet STT → transcript
fixer → typed text** (`listen.py`, new flat module).

- Three activation modes, persisted in `voice.json`: **ptt** push-to-talk (default —
  `/listen` or an F9 toggle that injects the transcript into the input line), **wake**
  (passive listening for "Gwen"/"Arwen" with a busy-guard so she never self-triggers),
  **off**. Wake mode starts with the REPL when configured.
- Local-only: Silero VAD driven directly (streaming, 512-sample windows) + Parakeet
  TDT 0.6B v3 int8 on CPU — measured RTF 0.08–0.32 with near-perfect transcripts.
- The transcript fixer reconstructs spoken punctuation and stem-fuzzy matches a glossary
  built from repo file names + user memory ("agent dot pie" → `agent.py`).
- End-to-end proven in the suite: a Kokoro-rendered wav played through capture → VAD →
  STT → fixer comes back as corrected text. 15 new tests (112 total, green).
- Nothing is recorded to disk; `ARWEN_VOICE_DEBUG=1` is a metadata-only trace.
- Also fixed: the barge-in bug that silenced every reply (`eb35bac`), zombie player
  reaping, and the no-cap "read every last word" override (`72f22c0`).
- **Queued next** (fully specced in ROADMAP.md): expression/emotion via the speech
  director + Chatterbox-Turbo on CUDA (measured RTF 0.132, ~4 GB VRAM), GpuBudget,
  audition round 2 for the expressive voice.

## [3.3.0] — 2026-11-27 — Voice out (Arwen speaks)

Slice one of the voice pipeline is live: **reply → spoken-form rewriter → sentence
chunker → Kokoro → speakers** (`voice.py`, new flat module).

- `/voice on|off|stop|list|test|<name>` — spoken replies, opt-in, persisted in
  `~/.config/arwen/voice.json` (0600). Default **heart**, alternate **lily** (the user's
  audition picks); swapping is one command and survives restarts.
- Local-only speech: Kokoro-82M ONNX on CPU (0.67 s load, ~0.5 s per first sentence,
  RTF ~0.14 — inside the <1.5 s speech-to-audio budget), raw PCM piped into
  aplay/paplay; paced voices stream through an `ffmpeg atempo` chain because the model
  export crashes on speed<1 (shimmed; documented in DEVELOPMENT.md).
- Spoken-form rewriter: code fences, diffs, tracebacks, tables, URLs and file paths are
  never spoken — "the code is on screen" instead; **she reads every last word of the
  reply** (user override — the 3-sentence cap is gone, opt-in only).
- Barge-in: any keystroke silences her mid-sentence; `/voice stop` on demand.
- Nothing is recorded to disk; the mic half (VAD → STT → fixer) is the next slice.
- 25 new tests (96 total, green); bench 15/15; live-proven through the REPL.

## [3.2.0] — 2026-11-27 — Voice audition, round 1

The voice build starts where the roadmap said it should: by ear (`4839899`).

- **`bench/voice_cast.py`** — 12 female Kokoro candidates: one FRIDAY-spirit default
  (crisp, warm, steady) plus a cast of unique, super-feminine/sultry personas
  (velvet, whisper, silk, posh …), two of them blends of two stock style vectors.
  Voice direction revised this day: only **one** voice is FRIDAY-like; the rest are
  their own characters.
- **`bench/audition.py`** — by-ear player: score sheet, blind mode, `--play`, and
  `--pick <voice> [more…]` (first = default, rest = favorites) writing
  `~/.config/arwen/voice.json` (0600). Samples stay in the local cache, never committed.
- **User picked by ear**: heart (default) + lily (alternate), swappable on demand —
  the voice build must include `/voice <name>` to switch live among favorites and
  persist the choice.
- Two kokoro-onnx traps found and shimmed: the 0.4.7 library feeds `speed` int32 where
  the v1.0 model declares float (session-level dtype shim), and `speed < 1.0` crashes
  the model export's decoder on every onnxruntime tested (1.24.1–1.32.0) — synthesis
  runs at 1.0 and pace is applied as a pitch-preserving `ffmpeg atempo` pass.
- Engine re-measured on this machine after the cache was wiped: Kokoro-82M CPU RTF
  ~0.14, first sentence ~0.3 s — inside the <1.5 s speech-to-audio budget with room.
- Suite still green (71) and bench fixtures verified (15) after the change.

## [3.1.0] — 2026-11-27 — Self-edit mode

Arwen can now develop her own source under explicit user control (`46c909d`, `c89c345`).

- **`/selfedit <what & why>`** — a typed grant (nothing the model says can enable it).
  Requires a clean git tree; records the HEAD snapshot for rollback. While granted: writes
  and commands touching her repo stop asking per-call; plan mode still blocks; dangerous
  commands still confirm; `/clear` revokes.
- **`/selfedit status | off | rollback`** — inspect, revoke, or hard-reset to the snapshot.
- **The test suite is the constitution**: the protocol demands the full suite after every
  substantive change, and the suite now *asserts her guardrails* — protected-path confirms,
  plan-mode blocks, danger confirms, grant lifecycle — so weakening `safety.py` fails the
  gate she must run.
- First self-authored commit: `46c909d` (Arwen improved the `web_search` docstring,
  verified the suite green, staged only her file, reported the restart requirement).
- Notably: the clean-tree gate refused its own author mid-development when the feature's
  code was uncommitted — the guard works.

## [3.0.2] — 2026-11-27 — Provider hardening

Fixes found by live use of the 9router integration.

- **Upstream error detail surfaced** (`63b45f7`): 503s from the gateway used to hide the
  real reason ("Insufficient balance, code 1113"). The error body is now parsed while the
  streaming connection is still open, so the fallback notice tells you exactly what broke.
- **Privacy heads-up only on boundary crossings** (`70a22c5`): the "leaves your machine"
  notice prints once when switching local→router, not on every router→router hop.
- **DeepSeek-style reasoning deltas** (`7545c07`): the free `oc/*` tier streams thinking in
  `delta.reasoning_content` — now routed to the "thinking…" indicator instead of being
  mistaken for content. Verified end-to-end against a free model with a tool round-trip.

Operational findings from the same session (not code): the free OpenCode tier was broken
by a missing `wreq-js` module in `~/.9router/runtime/` plus a stale gateway process — fixed
by `npm install` in the runtime dir and restarting 9router in its `--tray` mode. 15 of the
user's 50 router models work (all 10 `oc/*` free + 5 gemini flash-tier); the rest fail on
upstream billing or retirement.

## [3.0.0] — 2026-11-27 — Arwen: one deep-reasoning agent

The rebuild (`9490e72`). The entire swarm architecture — board, crew
(Dispatcher/Scout/Builder/Verifier), controller, views, scheduler, ~2,700 lines — was
removed, per the v2 design's own survival rule (the swarm had to beat the single loop on
the bench to live). Salvaged: the hardened prompt-mode parser (`parsing.py`) and the
permission layer (`safety.py`, simplified to one agent). Rebuilt as ten flat modules:

- **Models**: local Ollama `qwen36-35b-a3b-heretic:latest` (34.7B MoE, native tools +
  thinking + vision) as default **and** permanent fallback; **9router** (OpenAI-compatible
  gateway) opt-in via `/model` after `/9router key` (stored 0600, hidden input, redacted
  from output). Failed router turns rerun on the local model with a notice.
- **Deep reasoning over time**: `/think off|low|medium|high` (default high) with
  level-scaled thinking budgets (4k→14k tokens); Qwen3-family sampling (no repeat penalty —
  presence penalty instead, which preserves chain-of-thought); `keep_alive` keeps the 22GB
  model warm; **task scratchpad** — reasoning notes that persist across context trimming
  and re-inject every turn.
- **Modes**: `/mode chat|plan|build|research`. Plan mode is read-only *at the safety layer*
  — writes and exec are blocked until the user approves ("build it" / `/approve` flips to
  build mode). Build mode enforces plans and verification.
- **Deep research**: `/research <question>` — plan sub-questions → fresh-context research
  subagents (multi-query web search + fetch) → cited markdown report to `research/`.
- **Subagents**: `spawn_subagent` tool (explore/research/general roles, always read-only,
  main agent stays the writer) + `/subagent` to force one.
- **Skills**: markdown protocols with frontmatter, `load_skill` tool, `/skill` family
  (list/show/import/remove), import from local path or URL, shadowing
  project > user > builtin. Built-ins shipped: **commit, debug, review, research**.
- **Memory**: project (`ARWEN.md`) + user (`~/.config/arwen/memory.md`) layers, injected
  per turn, `remember`/`recall_memory` tools, secrets redacted before storage, 0600.
- **Renamed end to end**: launcher `arwen`, symlink `~/.local/bin/arwen`, `BARRY.md` →
  `ARWEN.md`, `BARRY_*` env → `ARWEN_*` (including the fish universal var), cache and
  config moved to `~/.cache|config/arwen`. Git history deliberately untouched.
- 62 tests at release; live-verified against the 35B (streaming, native tools, thinking
  display, safety confirmations, plan-mode block, full build-mode task with green tests).

## [2.0.0.dev1] — 2026-11-21 — the swarm experiment (since removed)

BARRY_V2.md phased build, now preserved only in git history (`90b58ba` holds the full
design doc, including the voice plan that still shapes the roadmap):

- Phase 0: bench/ with 12 golden tasks, headless runner, measured baselines (VRAM,
  tok/s, TTFT for qwen3:14b configs).
- Phase 1–2: blackboard core (typed entries, append-only event log, per-agent views,
  LLMScheduler, structured outputs), the crew, per-role tool permissions, autonomy
  levels, `/btw` **during** runs (live input — worth porting), `/crew`, `/board`.
- Solo-mode experiment; the measured decision: the single loop became the default engine.
- The persona became **Arwen** (FRIDAY-style, she/her) and got her logo.

Removed in v3 except where noted — the roadmap (`ROADMAP.md`) tracks which ideas survived
elsewhere.

## [1.x] — 2026-11-01 → 11-20 — Barry classic

The original single-loop local agent on Ollama:

- Dual-mode tool calling: native JSON schema for tool-capable models; a hardened
  multi-format text parser (```tool fences, `<function>` tags, OpenAI-style JSON, bare
  objects) for abliterated quants, plus a degeneration detector for word-salad spirals.
- 14 tools: web search/fetch, read/write/edit, glob/grep/list, run_python/run_shell,
  scan_project, update_plan, RAG index/search (ChromaDB + sentence-transformers).
- `/btw` side channel, `/model` hot-swap with saved config, context-window management,
  destructive-command confirmation, conversation save/load, streaming UI.
- Remote Ollama over Tailscale (SETUP.md) — tools run locally, only inference goes remote.
- The conventions that survive today: measure, don't guess; few dependencies; no numbers
  without a measurement from this machine.

## Unreleased

See **ROADMAP.md**. Headliners: voice (the original §10 design, preserved in full),
live-input `/btw` during runs, checkpoints with `/undo` + `/rewind`, TUI, repo map,
SearXNG fallback, and the `read_image` vision tool for the multimodal default model.
