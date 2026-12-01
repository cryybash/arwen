# Arwen

**A local-first, Claude-Code-style AI agent for coding, research and reasoning —
running entirely on your machine through [Ollama](https://ollama.com).**

One agent, no swarm: Arwen investigates, plans, builds, verifies and reports,
spawning fresh-context subagents when a task is big enough to deserve them.
She is also the agent inside the [Void](https://github.com/cryybash/Void)
terminal editor.

- **Bring your own model.** Arwen ships no model, downloads nothing, and starts
  cleanly with none. You point her at whatever local model you have.
- **Local-first and quiet.** No telemetry, no phone-home. Conversations, memory
  and history stay in local files with owner-only permissions.
- **Real work, verified.** Shell, files, tests, web, RAG and subagents — with a
  permission layer in code, not in a prompt.
- **Nothing leaves the machine** unless you explicitly opt into a cloud
  gateway (9router) for a turn, and she says so when you do.

> **Docs:** [SETUP](SETUP.md) — install & remote Ollama ·
> [DEVELOPMENT](DEVELOPMENT.md) — architecture, tests, contributing ·
> [CHANGELOG](CHANGELOG.md) — how we got here ·
> [ROADMAP](ROADMAP.md) — what's next ·
> [SECURITY](SECURITY.md) — privacy and reporting ·
> [LICENSE](LICENSE) — Apache-2.0

---

## Models — bring your own

**Arwen has no bundled model.** Any Ollama model works; models with native
tool calling work best.

```bash
# 1. Pull a local model (any that fits your machine)
ollama pull qwen3:14b

# 2. Start Arwen and pick it
arwen
/model                 # list every local Ollama model (and 9router, if connected)
/model qwen3           # switch and save; a bare id matches Ollama's :latest
```

Precedence: `ARWEN_MODEL` env → saved config
(`~/.config/arwen/config.json`) → built-in suggestion.

The built-in suggestion is `qwen36-35b-a3b-heretic:latest` (a 34.7B MoE with
native tools, thinking and vision, ~22 GB at Q4_K_M). It is only a
suggestion: if it is not installed, Arwen downloads nothing, assumes nothing,
and runs with **no model** until you pick one.

### No model is a normal state

If Ollama is not running, no models are installed, or the saved model was
removed, Arwen still starts:

- she says plainly that she has no model and will not answer a turn;
- `/model` still lists what is available, and picks one the moment you pull it;
- everything that does not need the LLM keeps working — startup scan, voice,
  and the Void editor integration.

In Void she is shown as **`no model`**, and Void withholds buffer text (there
is no model to send it to).

### 9router (optional cloud models)

An OpenAI-compatible [9router](https://9router.com) gateway can add cloud
models, opt-in:

```bash
/9router url http://localhost:20128   # if not the default
/9router key                          # hidden prompt; stored 0600
/model                                # local and gateway models, both listed
```

If a 9router model fails mid-turn, the turn is retried on your local model and
you are told why. 9router models are **not local**, so Void sends them no
buffer text unless you set `[agent] allow_remote = true`.

---

## Quick start

```bash
git clone https://github.com/cryybash/arwen.git
cd arwen
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
ln -sf "$PWD/arwen" ~/.local/bin/arwen    # make sure ~/.local/bin is on PATH
```

```bash
arwen                      # current directory
arwen ~/path/to/project    # a specific project
```

On startup Arwen scans the directory (project type, git status, structure),
loads project memory (`ARWEN.md`), user memory and her skills, then gets to
work. See **[SETUP.md](SETUP.md)** for remote-Ollama and server tuning.

---

## Inside Void

Arwen is Void's agent. Press `<C-a>` in
[Void](https://github.com/cryybash/Void) and her real REPL opens in a panel:
she sees the open buffers live, can open and switch tabs, and her edits arrive
as hunks you accept or reject. Every change waits for you.

Void talks to her over a private socket (the Void Agent Protocol, fd 3 of her
process). The model stays hers — that is why Void has no model setting:
`:arwen model <name>` in Void types her own `/model`, and her choice lives in
her config.

---

## What she does

### Deep reasoning over time

- **`/think off | low | medium | high`** (default **high**) scales the
  thinking budget.
- **Task scratchpad** — the `scratchpad` tool is a persistent reasoning
  ledger: decisions, findings and next steps that survive compaction and are
  shown back to her every turn.
- **Plan + work log** — the active plan and a capped record of what the task
  already did are injected into the system prompt every call, so compaction
  cannot lose the thread. Saved per directory and restored with `/resume`.
- **Auto-compaction** — older turns are replaced by a model-written handoff
  summary while the newest stay verbatim, so long tasks keep going instead of
  hitting a context wall. `/compact` does it on demand.
- **Dual-mode tool calling** — models with native tool support get a real JSON
  schema; prompt-mode models get a hardened parser plus a degeneration guard.
  The mode is auto-detected per model.

### Modes

`Shift+Tab` cycles chat → research → plan → build → auto while you type.

| Command | What it does |
|---|---|
| `/mode chat` | Conversation + tools (default) |
| `/mode plan` | Read-only investigation; writes blocked; proposes a plan |
| `/mode build` | Execution: plan for multi-step work, every change verified |
| `/mode research` | Deep-research pipeline; the cited report stays in the conversation |
| `/mode auto` | Build with normal confirmations auto-approved; a hard safety floor remains |
| `/approve` | Turn a plan into build mode |

### Subagents and skills

Fresh-context subagents for broad exploration and parallel research (`/subagent
<task>`; never writers — the main agent writes). Markdown skills load when a
task matches: built-ins are **commit**, **debug**, **review**, **research**;
add your own with `/skill import`.

### Self-editing her own source

Arwen can develop herself under a typed grant, never silently: `/selfedit
<what & why>` requires a clean git tree, records a snapshot, and can be revoked
or rolled back. The test suite asserts her own guardrails, so weakening them
turns it red.

### Memory

- **Project:** `ARWEN.md` in the project root, read at startup.
- **User:** `~/.config/arwen/memory.md`, across every project.
- Both are capped, searchable with `recall_memory`, saved with secrets
  redacted, and owner-only.

### Voice (optional, fully local)

`/voice on` speaks replies through a local Kokoro-82M engine; `/voice list`
picks a voice by ear. The optional studio tier (Chatterbox-Turbo, CUDA) adds
emotion control. Microphone input (`/listen`, F9, or a wake word) runs a local
VAD + Parakeet STT. Nothing is recorded or uploaded, and she never reads code,
diffs or tracebacks aloud.

### `/btw` side channel

Ask a quick question without disturbing the main task: `/btw what is JWT?`
answers in a separate context, then you are back.

---

## Commands

| Command | Description |
|---|---|
| `/model [name]` | List models / switch (saved) |
| `/9router [url\|key\|test]` | Manage the optional gateway |
| `/think [level]` | Reasoning budget: off / low / medium / high |
| `/mode [mode\|mode task]` | chat / plan / build / research / auto |
| `/plan` `/build` `/research` `/auto` `/chat` | Mode shortcuts (Shift+Tab cycles too) |
| `/approve` | Approve the current plan and switch to build |
| `/plan show` | The current task plan |
| `/compact` | Compact the context now |
| `/voice […]` `/listen` `/mic` `/theme` | Voice out/in, microphone, skin |
| `/subagent <task>` | Force a fresh-context subagent |
| `/skill …` | List / load / import / remove skills |
| `/remember <fact>` `/memory` | User memory |
| `/btw <q>` `/clearbtw` | Side channel |
| `/scan` `/index` `/search` `/clearindex` | Project scan and RAG |
| `/focus [task\|clear]` | What this session is working on |
| `/resume` `/clear` `/save` `/load` `/context` | Session |
| `/selfedit …` | Typed self-development grant |
| `/help` `/quit` | The obvious |

## Tools

20 tools, used automatically: web search/fetch · read/write/edit
(whitespace-tolerant multi-edit) · glob/grep/list · run_shell/run_python/
run_file · scan_project · update_plan · RAG index/search · load_skill ·
remember/recall_memory · spawn_subagent · scratchpad.

**Safety, in code not prompts:** destructive commands (`rm -rf`, `dd`,
`git reset --hard`, `sudo`, package installs, …) pause for y/N; sensitive paths
(`.ssh`, `.env`, keys) pause; writes outside the working root and to her own
source pause. Plan mode blocks writes. Auto mode keeps a hard floor
(catastrophic commands and sensitive files still stop). Secrets are redacted
before storage. Ctrl+C aborts a turn cleanly.

---

## File locations

| Path | Purpose |
|---|---|
| `arwen.py` | Entry point: REPL, commands, modes, agent loop |
| `modes.py` | Mode cycle, plan approval, permission-question detection |
| `llm.py` | Providers: Ollama + 9router, streaming, fallback, model checks |
| `tools.py` / `parsing.py` / `safety.py` | Tool registry / hardened parser / permission layer |
| `memory.py` / `skills.py` / `subagents.py` / `research.py` | Memory, skills, subagents, research |
| `rag.py` | ChromaDB RAG |
| `voice.py` / `listen.py` / `gpu.py` | Voice out, voice in, VRAM budget |
| `void_bridge.py` | The Void Agent Protocol side (only inside Void) |
| `arwen` | Bash launcher |
| `~/.config/arwen/config.json` | Saved model/9router/think (0600) |
| `~/.config/arwen/memory.md`, `skills/` | User memory, user skills |
| `~/.cache/arwen/` | Conversations, prompt history, RAG store (0700) |
| `bench/` / `tests/` | Golden-task bench / unittest suite |
| `DEVELOPMENT.md` / `CHANGELOG.md` / `ROADMAP.md` | Architecture & contributing / history / plans |

## Environment variables

| Variable | Default | Description |
|---|---|---|
| `ARWEN_OLLAMA_URL` | `http://localhost:11434` | Ollama endpoint. A URL aimed at the local machine resolves to `localhost`. |
| `ARWEN_MODEL` | — | Model override (`provider:id` or bare Ollama id) |
| `ARWEN_NUM_CTX` | `20480` | Context window |
| `ARWEN_THINK` | `high` | Reasoning level |
| `ARWEN_9ROUTER_URL` | `http://localhost:20128` | 9router gateway |
| `ARWEN_9ROUTER_KEY` | — | 9router API key (or `/9router key`) |
| `ARWEN_CONFIG_DIR` | `~/.config/arwen` | Config, memory and skills |
| `ARWEN_VENV` / `ARWEN_HOME` | auto | Launcher overrides (unusual checkouts) |

## Remote Ollama (optional)

Run Arwen on a laptop and inference on a GPU box over Tailscale or a LAN:

```bash
export ARWEN_OLLAMA_URL="http://<ollama-host>:11434"
arwen
```

Tools always run on the machine where Arwen runs; only LLM calls go remote. On
the Ollama host itself, a URL naming that host is rewritten to `localhost`, so
the same config works on both machines. Full instructions, including server
settings, are in **[SETUP.md](SETUP.md)**.

## Privacy

- No telemetry, no analytics, no crash reporting, no phone-home.
- Conversation saves, memory, task state and prompt history are local files,
  owner-only (`0600` files, `0700` dirs), capped and pruned.
- Secrets (private keys, tokens, cloud credentials) are redacted before
  storage.
- 9router models are opt-in, clearly flagged, and never used for buffer text
  in Void unless you allow it.
- See [SECURITY.md](SECURITY.md) for the details and how to report a problem.

## Requirements

- Python 3.12+ (3.14 tested)
- Ollama running locally, with at least one model pulled — or no model at all,
  if you just want to look around; Arwen starts either way
- Optional: `ripgrep` for fast search; `ffmpeg`/`aplay`/`paplay` for voice
- ChromaDB and sentence-transformers are pulled in by `requirements.txt` for
  RAG; voice engines are lazy and optional

## Tests & bench

```bash
venv/bin/python -m unittest discover tests    # 251 tests
venv/bin/python -m bench.run --verify         # the task checks are sound
venv/bin/python -m bench.run --agent arwen    # score on the golden tasks
```

## License

Apache License 2.0 — see [LICENSE](LICENSE). Arwen is an independent project;
"Arwen" here is the agent's name, not a reference to any other product.
