#!/usr/bin/env python3
"""Arwen — local AI coding & research agent, in the spirit of Claude Code.

One agent loop, no swarm. Local-first: the default and fallback model is the
Ollama-hosted qwen36-35b-a3b-heretic (a 34.7B MoE with native tool calling,
thinking, and vision); models behind a 9router API key can be selected with
/model and Arwen falls back to the local model automatically if they fail.

Core abilities:
  * native + prompt-mode tool calling (hardened multi-format parser)
  * reasoning levels: /think off|low|medium|high (deep reasoning by default)
  * task scratchpad — reasoning notes that persist across context compaction
  * modes: chat|plan|build|research|auto (Shift+Tab cycles; plan is read-only until approved;
    auto runs to completion without stopping for approval)
  * /btw side channel, /research deep-research pipeline, /subagent on demand
  * skills (loadable, importable), persistent memory (project + user), RAG
  * context-window auto-compaction (model-written handoff summaries), destructive-command
    confirmation, honest reports

Everything runs on your machine. 9router models are opt-in and flagged when
in use; no telemetry anywhere.
"""

import json
import os
import math
import hashlib
import atexit
import re
import time
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import requests
from prompt_toolkit import PromptSession
from prompt_toolkit.history import FileHistory
from rich.panel import Panel
from rich.text import Text

import arwen_ui as ui
import compact
import config
import listen as listen_mod
import llm
import memory
import modes
import research
import skills
import subagents
import tools as tools_mod
import void_bridge
import voice as voice_mod
from rag import rag_index, rag_search, rag_clear
from safety import Safety, redact
from tools import TOOLS, execute_tool, get_tools_description, build_ollama_tools, render_plan, scan_project

VERSION = "3.6.2"
REPO = Path(__file__).resolve().parent
DEFAULT_MODEL = llm.DEFAULT_MODEL

console = ui.console          # palette-themed (see arwen_ui.THEME)
RAIL = ui.Rail()               # the current turn's rail
CACHE_DIR = Path.home() / ".cache" / "arwen"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.chmod(CACHE_DIR, 0o700)

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
_cfg = config.load()
ui.apply(_cfg.get("theme", "auto"))       # skin: config / ARWEN_THEME, "auto" = desktop theme
MODEL: tuple[str, str] = config.parse_model(_cfg["model"])   # current session model
THINK: str = _cfg["think"]                                    # off | low | medium | high
MODE: str = "chat"                                            # chat | plan | build | research | auto
NONINTERACTIVE = False
WORK_DIR: str = os.getcwd()
SESSION_FOCUS: str = ""          # the current task, re-injected across mode switches/compaction

# -- model availability ------------------------------------------------------
# No model is a normal state: Arwen starts, says so, and refuses turns until
# /model picks one. Void is told an empty model id, so it withholds buffers.
_MODEL_CHECK: dict = {"key": None, "at": 0.0, "ok": False}
# "unknown" until startup//model decides: then "ok" or "missing". Unknown lets
# a direct caller (tests, --task) try, and the model call itself reports back.
MODEL_STATE = "unknown"


def _invalidate_model_check() -> None:
    _MODEL_CHECK.update(key=None, at=0.0, ok=False)


def _model_ok(ttl: float = 20.0) -> bool:
    """Is the selected model really runnable? Cached: Void's bridge asks every
    0.5 s, and each check is a local HTTP request."""
    key = (MODEL, _cfg.get("ollama_url"))
    c = _MODEL_CHECK
    if c["key"] == key and time.monotonic() - c["at"] < ttl:
        return c["ok"]
    ok = llm.model_available(MODEL)
    c.update(key=key, at=time.monotonic(), ok=ok)
    return ok


def current_model() -> tuple[str, str]:
    """What Void is told: an empty id when nothing is runnable right now, so it
    shows no model and sends no buffer text."""
    return MODEL if _model_ok() else (MODEL[0], "")


def _model_turn_ready() -> bool:
    """Whether a model turn can start. Before the first check we let the call
    speak for itself; after a check says "missing", only start once a model has
    actually appeared."""
    global MODEL_STATE
    if MODEL_STATE != "missing":
        return True
    if _model_ok():
        MODEL_STATE = "ok"
        return True
    return False

conversation: list[dict] = []     # main conversation (neutral history format)
btw_history: list[dict] = []      # /btw side channel (separate context)
TASK_NOTES: list[str] = []       # the task scratchpad
WORK_LOG: list[str] = []         # compact record of actions taken this task
WORK_LOG_MAX = 48                # entries kept (older ones fall off)

STATS = {"llm_calls": 0, "prompt_tokens": 0, "eval_tokens": 0, "tool_calls": [],
         "denied": [], "nudges": [], "auto_approved": [], "hit_round_limit": False,
         "compactions": 0,
         # Live context accounting: Ollama/9router prompt count for the last real
         # turn, plus the message index it was measured at and the fixed prompt
         # overhead (system + tool schema) measured from it.
         "context_tokens": 0, "context_len": -1, "context_overhead": 0,
         "compact_cooldown": 0}

MAX_TOOL_ROUNDS = 24        # tool rounds before a "continue" nudge (auto-compaction handles context)

# UI hooks for the lower layers
def _say(text: str) -> None:
    """Lower-layer notices: on the rail mid-turn, plain otherwise."""
    if RAIL.active:
        RAIL.note(text)
    else:
        console.print(text)


llm.notice = _say
subagents.progress = _say
research.progress = subagents.progress

# Voice out: worker thread starts with the process; the 325 MB model loads lazily
# on the first spoken sentence. Engine import is lazy inside voice.py too.
VOICE = voice_mod.Speaker()
if VOICE.enabled and VOICE.cfg.get("engine") == "chatterbox-turbo":
    VOICE.prewarm()      # studio load (~15-25 s with the torch import) absorbed at startup
atexit.register(VOICE.close)

# The ears: push-to-talk capture + VAD + Parakeet STT. All heavy models load lazily;
# the glossary (for the transcript fixer) comes from repo file names + user memory.
def _build_glossary() -> list[str]:
    names: list[str] = []
    for root, dirs, files in os.walk(WORK_DIR):
        depth = root[len(WORK_DIR):].count(os.sep)
        if depth >= 3 or any(d.startswith((".", "venv", "node_modules")) for d in dirs):
            dirs[:] = [d for d in dirs if not d.startswith((".", "venv", "node_modules", "__pycache__"))]
        for f in files:
            if not f.startswith(".") and Path(f).suffix in (".py", ".md", ".json", ".toml", ".ts", ".js", ".sh"):
                names.append(f)
    try:
        mem = memory.show_user_memory()
        terms = [line.strip("- ").strip() for line in mem.splitlines() if line.strip()]
        names.extend(terms)
    except Exception:
        pass
    return listen_mod.glossary_from_files(names)


_VCFG = voice_mod.load_config()
_PROJECT_CONTEXT: list[str] = []            # set by main(); wake turns run in a thread
# Capture device: voice.json `input_device` (an ALSA pcm name). Set for the
# JLab GO Talk: the PipeWire route delivers rumble/garbage for this device
# while direct ALSA (plughw:CARD=Talk) delivers clean speech — measured with
# simultaneous captures of the same utterance (see DEVELOPMENT.md).
_IN_DEV = _VCFG.get("input_device")
EARS = listen_mod.Ears(
    glossary=_build_glossary(),
    mode=_VCFG.get("activation") if _VCFG.get("activation") in ("ptt", "wake") else "ptt",
    wake_words=_VCFG.get("wake_words") or ["arwen"],
    is_busy=lambda: TURN_ACTIVE or VOICE.speaking,
    source_factory=(lambda: listen_mod.ArecordSource(device=_IN_DEV)) if _IN_DEV else None,
    on_mic=lambda err: _on_mic(err),
)
_MIC_DOWN: list[str] = []                     # the outage last reported, if any


def _on_mic(err: str | None) -> None:
    """Wake-mode capture state. Say so when the mic is taken and when it's
    back — never claim she's listening while she's deaf."""
    if err:
        _MIC_DOWN[:] = [err]
        console.print(f"[yellow]🎙 Not hearing you: {err}[/yellow]")
    elif _MIC_DOWN:
        _MIC_DOWN.clear()
        console.print("[cyan]🎙 Mic back — say 'Arwen'[/cyan]")


def _greet_and_listen() -> None:
    """Voice greeting, then arm the ears: the next utterance dispatches
    without the wake word (the spoken reply to her question)."""
    VOICE.cfg.setdefault("enabled", True)
    VOICE.say("Hey boss — I'm up. What do you need?")
    VOICE.flush()            # she finishes before the mic reopens: no self-trigger
    EARS.arm_next = True
    console.print("[cyan]🎙 Arwen is listening — just tell her.[/cyan]")


def _on_wake_command(text: str) -> None:
    """Wake word fired. Empty command = 'Arwen' alone → a voice greeting plus
    one ungated spoken follow-up."""
    if not text:
        _greet_and_listen()
        return
    console.print(f"[cyan]🎙 Arwen →[/cyan] {text}")
    run_turn(text, _PROJECT_CONTEXT[0] if _PROJECT_CONTEXT else "")


EARS.on_command = _on_wake_command

# ---------------------------------------------------------------------------
# Tool bindings (functions that need session state or other modules)
# ---------------------------------------------------------------------------
_safety = Safety([Path(WORK_DIR).resolve()])


def tool_scratchpad(text: str = "", action: str = "add") -> str:
    """Persistent task notes — the 'reasoning over time' carrier."""
    if action == "clear":
        TASK_NOTES.clear()
        return "Scratchpad cleared."
    note = str(text).strip()
    if not note:
        return "Error: empty note."
    TASK_NOTES.append(note)
    del TASK_NOTES[:-40]  # hard cap
    return f"Noted. ({len(TASK_NOTES)} notes on the scratchpad)"


def _log_work(tool_name: str, args: dict, result_text: str) -> None:
    """Record what a tool actually did, compactly.

    This is the harness's own memory of the task, so a compaction (or a
    confused model) can't make it re-read files it already read or rebuild what
    already exists. Only durable actions are logged — not every tool result.
    """
    args = args or {}
    entry = ""
    if tool_name in ("write_file", "edit_file"):
        path = str(args.get("path") or args.get("file") or "?")
        entry = f"{'created' if tool_name == 'write_file' else 'edited'} {path}"
    elif tool_name in ("run_shell", "run_python"):
        # Commands can carry tokens; redact before this is echoed back and
        # written to the task-state cache.
        cmd = redact(str(args.get("command") or "python"))
        failed = (ui.looks_failed(result_text)
                  or "[stderr]" in result_text
                  or "timed out" in result_text.lower())
        entry = f"ran {cmd[:140]} → {'FAILED' if failed else 'ok'}"
    elif tool_name == "read_file":
        entry = f"read {args.get('path') or '?'}"
    elif tool_name in ("grep_files", "glob_files"):
        entry = f"{tool_name} {str(args.get('pattern') or '')[:80]}"
    if not entry:
        return
    if WORK_LOG and WORK_LOG[-1] == entry:
        return
    WORK_LOG.append(entry)
    del WORK_LOG[:-WORK_LOG_MAX]


def _plan_remaining() -> list[dict]:
    """Steps of the active plan that are not marked done."""
    return [s for s in tools_mod.PLAN if s.get("status") != "done"]


# ---------------------------------------------------------------------------
# Task state on disk (plan + work log) — survives a restart
# ---------------------------------------------------------------------------
# Local, owner-only, capped and short-lived: it is the minimum needed to pick a
# task back up in the same directory, not a transcript. Nothing leaves the
# machine, and it expires after a day. /clear removes it.
TASK_STATE_TTL_HOURS = 24


def _task_state_path() -> Path:
    key = hashlib.sha1(str(Path(WORK_DIR).resolve()).encode()).hexdigest()[:12]
    return CACHE_DIR / f"taskstate_{key}.json"


def _save_task_state() -> None:
    if not (tools_mod.PLAN or WORK_LOG):
        return
    _prune_task_states()
    data = {
        "work_dir": WORK_DIR,
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "focus": SESSION_FOCUS,
        "plan": tools_mod.PLAN[:40],
        "work_log": WORK_LOG[-WORK_LOG_MAX:],
    }
    path = _task_state_path()
    try:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2))
        os.chmod(tmp, 0o600)
        tmp.replace(path)
    except OSError:
        pass


def _prune_task_states() -> None:
    """Delete task-state files past their TTL (they are small, but not forever)."""
    cutoff = datetime.now().timestamp() - TASK_STATE_TTL_HOURS * 3600
    try:
        for p in CACHE_DIR.glob("taskstate_*.json"):
            try:
                if p.stat().st_mtime < cutoff:
                    p.unlink()
            except OSError:
                pass
    except OSError:
        pass


def _task_state_age(path: Path) -> float | None:
    """Age in hours, or None if the file is absent/corrupt/another directory."""
    try:
        data = json.loads(path.read_text())
        if str(data.get("work_dir") or "") != WORK_DIR:
            return None
        saved = datetime.fromisoformat(str(data.get("saved_at")))
    except (OSError, ValueError, TypeError):
        return None
    return (datetime.now() - saved).total_seconds() / 3600.0


def _load_task_state() -> bool:
    """Restore this directory's last plan and work log. Returns success."""
    global SESSION_FOCUS
    path = _task_state_path()
    age = _task_state_age(path)
    if age is None:
        return False
    if age > TASK_STATE_TTL_HOURS:
        try:
            path.unlink()
        except OSError:
            pass
        return False
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return False
    tools_mod.PLAN[:] = [s for s in data.get("plan") or [] if isinstance(s, dict)]
    WORK_LOG[:] = [str(x) for x in data.get("work_log") or []][-WORK_LOG_MAX:]
    if data.get("focus"):
        SESSION_FOCUS = str(data["focus"])[:400]
    return bool(tools_mod.PLAN or WORK_LOG)


def _task_state_hint() -> str:
    path = _task_state_path()
    age = _task_state_age(path)
    if age is None or age > TASK_STATE_TTL_HOURS:
        return ""
    try:
        saved = str(json.loads(path.read_text()).get("saved_at") or "")
    except (OSError, ValueError):
        saved = ""
    return f"Saved task state for this directory ({saved}) — /resume to restore the plan and work log."


TOOLS["rag_index"]["function"] = rag_index
TOOLS["rag_search"]["function"] = rag_search
TOOLS["load_skill"]["function"] = skills.tool_load_skill
TOOLS["remember"]["function"] = memory.tool_remember
TOOLS["recall_memory"]["function"] = memory.tool_recall
TOOLS["spawn_subagent"]["function"] = subagents.tool_spawn_subagent
TOOLS["scratchpad"]["function"] = tool_scratchpad


def set_workdir(root: str) -> None:
    global WORK_DIR, _safety
    WORK_DIR = str(Path(root).resolve())
    os.chdir(WORK_DIR)
    tools_mod.PROJECT_DIR = WORK_DIR
    _safety = Safety([Path(WORK_DIR).resolve()])


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------
_PERSONA_PATH = REPO / "persona.md"


def _persona() -> str:
    try:
        return _PERSONA_PATH.read_text(errors="replace").strip()[:1500]
    except OSError:
        return ("You are Arwen, the user's engineering assistant, in the spirit of FRIDAY. "
                "You are female (she/her). Crisp, efficient, quietly confident.")


_REASONING_NUDGES = {
    "off": "",
    "low": "Think briefly before acting — a few sentences of reasoning at most; act quickly on simple matters.",
    "medium": "Think through each step methodically before acting.",
    "high": ("This is deep-reasoning mode. Before every action, reason carefully and thoroughly about "
             "the problem, the options, and the consequences. Prefer being right over being fast. "
             "On complex work: decompose the problem, check your assumptions against the actual code, "
             "reason about edge cases before writing, and reconsider your approach when evidence "
             "contradicts it."),
}

_MODE_BLOCKS = {
    "chat": """## How you work
- **Understand before acting.** Read the relevant files before changing them. Never guess at file contents — use read_file, grep_files, glob_files.
- **Edit surgically.** Use edit_file to modify existing files (it only changes what you target). Use write_file ONLY for brand-new files.
- **Verify.** After changes, run tests, check syntax, or run the code where you can. Report honestly if something fails — show the error. Never say it works until you have run it.
- **Deliver what was asked.** If the user asks for output in a file, write that file — an answer only in chat does not count.
- **Research rigorously.** Search the web, fetch pages, synthesize, and cite sources (URLs).
- **Use git** (via run_shell) to check status and make commits when appropriate.
- **Don't over-tool.** Answer directly from your own knowledge when a tool isn't needed.
- **Keep going.** Multi-step work may take many tool rounds — there is no fixed tool-call budget, and the harness compacts the context automatically when it fills. If told a stretch limit was reached, continue from the summary instead of stopping.
- **Reason over time.** On multi-step work, keep the task scratchpad updated with decisions and findings after every substantive step — it survives context compaction and keeps your reasoning thread unbroken.
- **Safety.** Destructive or system-changing shell commands (rm -rf, dd, mkfs, chown -R, network/firewall/systemctl changes, sudo, piping curl to a shell) will pause for the user's confirmation — expect that and explain what you intend before running them.""",
    "plan": """## Plan mode — READ ONLY
You are in PLAN MODE. Investigate thoroughly with read-only tools (read_file, grep_files, glob_files, scan_project, web) and produce a concrete implementation plan:
- What you found (current state of the relevant code, with file paths).
- The plan: ordered steps, files to create/modify, key decisions and alternatives.
- Risks and what you'd verify at each step.
Write/exec tools are BLOCKED in plan mode — do not call them. When your plan is complete, present it and ask the user to approve (they'll say "build it" or run /approve).""",
    "build": """## Build mode
You are in BUILD MODE — heads-down execution of an agreed plan or task.
- **Plan first.** For anything beyond one or two steps, call update_plan with the FULL step list before starting, and keep statuses current as you go.
- **The plan is the finish line.** A reply that stops while plan steps are still pending is not a finished task — the harness will send you back to continue. Mark a step done only when it is verified, and drop a step explicitly (one-line reason) if it is no longer needed.
- **Keep going.** There is no fixed tool-call limit; the harness compacts the context automatically. If told a stretch limit was reached, continue from the summary instead of stopping.
- **Reason over time.** After every substantive step, record decisions and findings on the scratchpad. Review your notes before planning the next action.
- **Edit surgically.** edit_file for modifications, write_file only for new files.
- **Verify every change.** Run the code, tests, or a syntax check after each change — before claiming it works. Never say "done" without showing what you ran.
- **Subagents.** For broad exploration or parallelizable research, spawn_subagent keeps this context clean.
- **Honest report.** End with: what changed, what was verified (commands + results), what wasn't.""",
    "auto": """## Auto mode — finish the job
You are in AUTO MODE. The user has authorized you to take this task all the way to done without stopping for approval.
- **Never ask permission.** Do not end a turn with "would you like me to…", "shall I…" or "let me know". Pick the most reasonable option, say briefly what you chose, and continue.
- **Build discipline still applies.** For multi-step work call update_plan with the full step list and keep it current; edit surgically; verify every change; keep the scratchpad updated.
- **The plan is the finish line.** Stopping while plan steps are pending counts as an unfinished turn; the harness will tell you to continue. Mark steps done only when verified, or drop them with a reason.
- **Stop only when done.** Stop when the task is genuinely finished, or when you are truly blocked by information that cannot be reasonably inferred. In that case, state the single blocking question and everything you completed.
- **Hard safety floor.** Catastrophic system commands (disk formatting, root deletion, shutdown, network teardown) and sensitive files (.ssh, .env, keys) still pause for confirmation, and editing your own source still needs /selfedit. If one is refused, take the safe path and keep going.""",
    "research": """## Research mode
Every non-command input becomes a deep-research task. The report is saved into this conversation as well as to research/, so plan and build turns keep the findings. Stay anchored to the current task and project — user memory is background, never the task.""",
}


def build_system_prompt(project_context: str, native: bool) -> str:
    provider, mid = MODEL
    provider_note = ("running locally via Ollama" if provider == "ollama"
                     else "served through the 9router gateway (your request leaves this machine)")
    identity = f"You are Arwen, running on the user's machine. Current model: {mid} ({provider_note})."

    # Persona
    persona_block = f"## Persona\n{_persona()}"

    # Reasoning level
    reason_block = ""
    if THINK != "off" and (nudge := _REASONING_NUDGES.get(THINK)):
        reason_block = f"## Reasoning level: {THINK}\n{nudge}"

    # The task anchor: survives mode switches and compaction. User memory spans
    # projects, so it must never outrank what the user asked for right now.
    focus_block = ""
    if SESSION_FOCUS:
        focus_block = (f"## Current task (session focus — stays fixed across mode switches)\n"
                       f"{SESSION_FOCUS}\n"
                       "Work on this task. Background memory is context, not the task: never resume "
                       "an older project unless the user asks for it. If the user clearly moves on, "
                       "follow the new request.")

    # Mode block
    mode_block = _MODE_BLOCKS.get(MODE, _MODE_BLOCKS["chat"])
    if MODE == "plan":
        mode_block += "\nDo not attempt to run commands or write files; they are refused."

    # Tools
    if native:
        tool_block = """## Tools
You have real tools available (file I/O, edit, search, web, shell, Python, git, plan, RAG, skills, memory, scratchpad, subagents).
Call them through the tool-calling interface — do NOT write tool calls as text or code blocks.
Call multiple tools when it helps. After tools return, use their results to continue."""
    else:
        tool_block = f"""## Tools
This model has no native tool support, so call tools by emitting a fenced block.
Use EXACTLY this format and NOTHING else (no XML, no <function> tags, no <tool_call>).
The JSON MUST contain a "tool" field (the tool's name) and an "args" object.

Example — to read a file you would emit exactly:

```tool
{{"tool": "read_file", "args": {{"path": "requirements.txt"}}}}
```

Rules:
- ALWAYS include the "tool" field. A block without a "tool" name is ignored.
- Put every argument inside "args".
- Emit one block per tool call; you may emit several. After tools return, continue.

Available tools:
{get_tools_description()}"""

    # Skills
    skill_lines = skills.list_lines(WORK_DIR)
    skills_block = "## Skills\nCall load_skill(name) as soon as a task matches one of these — then follow it:\n" + "\n".join(skill_lines)

    # Memory
    mem = memory.startup_context(WORK_DIR)
    memory_block = ""
    if mem["project"] or mem["user"]:
        parts = []
        if mem["project"]:
            parts.append(f"### Project memory ({memory.PROJECT_MEMORY_NAME})\n{mem['project']}")
        if mem["user"]:
            parts.append(f"### What you remember about the user\n{mem['user']}")
        memory_block = ("## Memory\n" + "\n\n".join(parts) +
                        "\nUse remember() for durable facts and recall_memory() to search them. "
                        "This spans sessions and projects: it is background, never the current task.")

    # Scratchpad
    scratch_block = ""
    if TASK_NOTES:
        notes = "\n".join(f"- {n}" for n in TASK_NOTES[-12:])
        scratch_block = f"## Task scratchpad (persists across context compaction — your running reasoning)\n{notes}"

    # Plan: injected every call, not just returned once as a tool result. This
    # is what keeps a long task on course after the conversation is compacted.
    plan_block = ""
    if tools_mod.PLAN:
        plan_block = ("## Plan (persists across compaction — work through it in order)\n"
                      f"{render_plan()}\n"
                      "Keep it current with update_plan; do not restart finished steps.")

    # Work log: what this task has already done, so a compacted context cannot
    # make her re-read or rebuild it.
    work_block = ""
    if WORK_LOG:
        lines = "\n".join(f"- {e}" for e in WORK_LOG[-18:])
        work_block = ("## Work log (already done in this task — do not redo or re-read "
                      "unless something may have changed)\n" + lines)

    # Self-edit grant
    selfedit_block = ""
    if _safety.selfedit:
        g = _safety.selfedit
        selfedit_block = f"""## Self-edit mode — ACTIVE
You may edit your own source code ({REPO}) for this task: {g['description']}
Protocol:
- Plan before editing; keep decisions and findings on the scratchpad as you go.
- Edit surgically, one subsystem at a time. Never delete or weaken your own safety layer (safety.py) — its behavior is asserted by the test suite you must run.
- After EVERY substantive change, run the full test suite with run_shell: `cd {REPO} && venv/bin/python -m unittest discover tests`. A change is not done while any test fails — fix or revert until green.
- Commit your work at the end with a conventional message.
- Your running process holds the old code in memory: changes take effect on next launch. List every file you changed in your final report so the user knows to restart.
- The user can undo all of it: pre-edit snapshot {g['pre_hash'][:12]}, rollback via /selfedit rollback."""

    # Inside the Void editor (empty when she runs standalone)
    void_block = void_bridge.context_block()

    # Project context
    project_block = ""
    if project_context:
        project_block = f"## Current Project\nYou are working in this directory. Here is what you know about it:\n\n{project_context}\n\nAll relative file paths are relative to this project root. Use scan_project to refresh."

    return f"""{identity}

Working directory: {WORK_DIR}
{persona_block}
{reason_block}
{focus_block}
{mode_block}
{selfedit_block}
{tool_block}
{skills_block}
{memory_block}
{plan_block}
{scratch_block}
{work_block}
{project_block}
{void_block}

## Output style
- Be concise and well-structured. Short paragraphs (2-3 sentences), bullets for lists, markdown tables for comparisons.
- Write clean, working, idiomatic code. Explain what you changed and why — briefly.
- End every sentence with proper punctuation. Never chain words or clauses without punctuation."""


# ---------------------------------------------------------------------------
# Context-window management
# ---------------------------------------------------------------------------
def _est_tokens(msgs: list[dict]) -> int:
    return compact.estimate_tokens(msgs)


def _live_tokens() -> int:
    """Best estimate of the *whole* prompt (system + conversation).

    The last real provider call reports an exact prompt token count; add the
    messages that arrived since then (assistant turn + tool results). Fall back
    to the character heuristic before the first call or after a reset.
    """
    base = int(STATS.get("context_tokens") or 0)
    at = int(STATS.get("context_len", -1))
    overhead = int(STATS.get("context_overhead") or 0)
    if base and 0 <= at <= len(conversation):
        return base + _est_tokens(conversation[at:])
    return _est_tokens(conversation) + overhead


def _context_budget() -> int:
    """Whole-prompt tokens allowed before compaction (fraction of num_ctx)."""
    try:
        ctx = int(_cfg.get("num_ctx") or 20480)
    except (TypeError, ValueError):
        ctx = 20480
    try:
        frac = float(_cfg.get("compact_at", 0.55))
    except (TypeError, ValueError):
        frac = 0.55
    frac = min(max(frac, 0.30), 0.95)
    return max(1024, int(ctx * frac))


def _keep_tokens() -> int:
    """Recent history kept verbatim after a compaction."""
    try:
        ctx = int(_cfg.get("num_ctx") or 20480)
    except (TypeError, ValueError):
        ctx = 20480
    try:
        frac = float(_cfg.get("compact_at", 0.55))
    except (TypeError, ValueError):
        frac = 0.55
    return max(1024, int(ctx * min(0.20, max(0.10, frac * 0.4))))


def _max_tool_rounds() -> int:
    """Hard safety cap for one user turn. Compaction continues the task long
    before this; it only exists to stop a genuinely runaway loop."""
    try:
        n = int(_cfg.get("max_tool_rounds", 96))
    except (TypeError, ValueError):
        n = 96
    return max(MAX_TOOL_ROUNDS, min(n, 1000))


def _summarize_context(system: str, user: str) -> str:
    """One silent LLM call for the compactor — no tools, no streaming."""
    result = llm.chat_with_fallback([{"role": "user", "content": user}], system,
                                    model=MODEL, think="off")
    _accumulate_usage(result)
    return result.get("content") or ""


def _compact_limits() -> tuple[int, int]:
    """(keep_tokens, max_summary_chars) sized for the current prompt overhead.

    The budget covers the whole prompt, so the fixed cost of the system prompt
    and tool schema must be reserved before deciding how much recent history to
    keep verbatim. Compaction aims for a *low-water* mark well under the trigger
    (not just barely below it): otherwise the next tool result re-crosses the
    threshold and the session compacts every round, losing more each time.
    """
    budget = _context_budget()
    try:
        ctx = int(_cfg.get("num_ctx") or 20480)
    except (TypeError, ValueError):
        ctx = 20480
    try:
        frac = float(_cfg.get("compact_at", 0.55))
    except (TypeError, ValueError):
        frac = 0.55
    overhead = max(0, int(STATS.get("context_overhead") or 0))
    # Before the first measured call the overhead is unknown; reserve a quarter
    # of the window for the system prompt + tool schema.
    overhead = max(overhead, int(ctx * 0.22))
    # Target after compaction: ~0.45 × ctx, and never above the trigger itself.
    target = int(ctx * min(max(frac - 0.10, 0.35), 0.50))
    # The summary is the durable part; give it room, but not the whole budget.
    summary_chars = min(4000, max(1200, int(budget * 0.30)))
    summary_tokens = summary_chars // 4
    keep = min(_keep_tokens(), target - overhead - summary_tokens - 512)
    return max(512, keep), summary_chars


def _compact_context(force: bool = False, *, keep_tokens: int | None = None,
                     max_summary_chars: int | None = None) -> dict | None:
    """Summarize older turns in place. Returns stats, or None if not needed."""
    try:
        ctx = int(_cfg.get("num_ctx") or 20480)
    except (TypeError, ValueError):
        ctx = 20480
    keep, summary_chars = _compact_limits()
    # One summarizer call should hold as much of the old transcript as fits;
    # chunking costs an extra model call (and a merge), so keep it rare. Size it
    # in the model's real window: a prompt that overflows num_ctx comes back
    # empty, which is what silently degraded earlier summaries to a raw digest.
    chunk_chars = max(4000, min(int(ctx * 1.2), 40000))
    stats = compact.compact(
        conversation, _summarize_context,
        trigger_tokens=None if force else _context_budget(),
        keep_tokens=keep_tokens if keep_tokens is not None else keep,
        keep_min=2,
        max_tail_tokens=keep_tokens if keep_tokens is not None else keep,
        chunk_chars=chunk_chars,
        max_summary_chars=max_summary_chars if max_summary_chars is not None
        else summary_chars,
    )
    if stats:
        # The measured prompt count belongs to the pre-compaction history.
        STATS["context_tokens"] = 0
        STATS["context_len"] = -1
        # Give the next rounds room to work before considering another pass;
        # a 1-round cooldown is what produced compaction every other round.
        STATS["compact_cooldown"] = 2
    return stats


def _compact_summary(stats: dict) -> str:
    text = (f"Context compacted — {stats['summarized']} earlier messages summarized, "
            f"~{stats['before']} → ~{stats['after']} tokens.")
    if stats.get("fallback"):
        text += " (model summary failed; deterministic digest used)"
    return text


def _manage_context(force: bool = False) -> bool:
    """Keep the conversation within the model's context budget.

    1. A single huge tool result is trimmed so it cannot own the window.
    2. When usage passes the auto-compact threshold, older turns are replaced
       by a model-written handoff summary; the newest turns stay verbatim.
    The scratchpad, plan and memory live in the system prompt, so they survive.
    """
    if not conversation:
        return False
    try:
        ctx = int(_cfg.get("num_ctx") or 20480)
    except (TypeError, ValueError):
        ctx = 20480
    # Per-message caps are sized against the window, not a fixed 30k: on a 20k
    # window one 30k-char tool result is most of the usable history on its own.
    compact.cap_oversized(conversation,
                          soft_limit=max(3000, int(ctx * 0.60)),
                          hard_limit=max(6000, int(ctx * 0.90)))
    if not force and not _cfg.get("auto_compact", True):
        return False
    tokens = _live_tokens()
    # The cooldown only delays a pass while there is room to work. Crossing the
    # trigger (or 92% of the raw window) must compact now: that is the whole
    # point of the budget. The low-water target, not the cooldown, is what
    # prevents the compact-every-round loop.
    over = tokens > _context_budget() or tokens > int(ctx * 0.92)
    if not force and not over:
        if int(STATS.get("compact_cooldown") or 0) > 0:
            STATS["compact_cooldown"] = int(STATS["compact_cooldown"]) - 1
        return False
    if force and tokens < 500:
        return False
    _say("[dim]Compacting context — summarizing older turns (this can take a moment)...[/dim]")
    if RAIL.active:
        RAIL.thinking()          # a long summarizer call shouldn't look like a hang
    try:
        stats = _compact_context(force=True)
    finally:
        if RAIL.active:
            RAIL.ensure_line()
    if not stats:
        return False
    STATS["compactions"] = STATS.get("compactions", 0) + 1
    _say(f"[dim]{_compact_summary(stats)}[/dim]")
    return True


# ---------------------------------------------------------------------------
# Confirmation
# ---------------------------------------------------------------------------
def _confirm(description: str) -> bool:
    if NONINTERACTIVE:
        STATS["denied"].append(description)
        console.print(f"\n[yellow]⚠ Auto-denied (noninteractive): {description}[/yellow]")
        return False
    return RAIL.ask(description)


# ---------------------------------------------------------------------------
# Main chat loop
# ---------------------------------------------------------------------------
_EMPTY_NUDGE = ("[Harness] Your last reply was empty. Either call a tool to continue the task, "
                "or give your final answer.")
_EMPTY_PLAN_NUDGE = ("[Harness] Your last reply was empty, and the task is not finished. "
                     "Continue with the next unfinished plan step: {step}. Call a tool now.")
_VERIFY_NUDGE = (
    "[Harness] You changed files but haven't run anything since the last change. Before finishing, "
    "prove it works: run the code, the tests, or the exact command from the request with run_shell or "
    "run_python. If it fails, fix it and run it again. Then report what you ran and the result."
)
_SELFEDIT_VERIFY_NUDGE = (
    "[Harness] You are editing your own source code. Run the full test suite NOW with run_shell "
    "(cd to your repo root and run: venv/bin/python -m unittest discover tests). "
    "A change is not done while any test fails — fix or revert until the suite is green, "
    "then report the result."
)
_PLAN_NUDGE = (
    "[Harness] This looks like multi-step work. Call update_plan with the full list of steps "
    "(status pending/in_progress/done) before going further, and keep it current."
)
_PLAN_CONTINUE_NUDGE = (
    "[Harness] The plan still has unfinished steps:\n{steps}\n"
    "Do not stop here — continue with the next unfinished step now. If a step is genuinely "
    "blocked or no longer needed, call update_plan to mark it done (or drop it) with a "
    "one-line reason, then continue with what remains."
)
_STALL_NUDGE = (
    "[Harness] You are repeating work: {what}. The Work log and Plan in your system prompt "
    "already record what you have done. Do not re-read or rebuild it — take the next "
    "action (edit, run, or plan step) instead."
)
_CONTINUE_NUDGE = (
    "[Harness] Long task — you have worked through many tool rounds. Continue from exactly where "
    "you left off: use the summary above (if the harness compacted older turns), your scratchpad "
    "and your plan. Do not repeat completed work; verify what remains and finish."
)
_WRAPUP_NUDGE = (
    "[Harness] The hard tool-round safety limit has been reached. Do not call any more tools. "
    "In a few sentences, report what you changed, what you verified, and what remains unfinished."
)
_NO_LIMIT_NUDGE = (
    "[Harness] There is no fixed tool-call limit in this harness — that is not a reason to stop. "
    "The context window is compacted automatically when it fills. Continue the task, finish the "
    "remaining steps, and verify the result."
)
# The model sometimes invents a tool budget and stops ("reached my 15-tool limit").
# Catch that final text once and tell it plainly that no such limit exists.
_TOOL_LIMIT_RE = re.compile(
    r"\b(?:tool[- ]?calls?|tool[- ]?rounds?)\b[^.\n]{0,40}\b(?:limit|cap|maximum)\b"
    r"|\b(?:maximum|max)(?: number of)? (?:tool[- ]?calls?|tool[- ]?rounds?)\b"
    r"|\breached (?:the |my )?(?:tool[- ]?call |tool[- ]?round )?(?:limit|maximum|cap)\b"
    r"|\b15[- ]tool",
    re.IGNORECASE,
)
_APPROVAL_MSG = (
    "[Harness] The user approved your plan. You are now in BUILD MODE: call update_plan with the "
    "plan's steps, then implement each step, keeping the plan and your scratchpad updated. "
    "Verify every change before reporting done."
)
_AUTO_CONTINUE_NUDGE = (
    "[Harness] AUTO MODE is active: do not ask for permission or confirmation. Choose the most "
    "reasonable option, say briefly what you chose, and continue until the task is complete. "
    "Only stop if you are truly blocked by information that cannot be inferred."
)


def _accumulate_usage(result: dict) -> None:
    u = result.get("usage") or {}
    STATS["llm_calls"] += u.get("llm_calls", 0)
    STATS["prompt_tokens"] += u.get("prompt", 0)
    STATS["eval_tokens"] += u.get("eval", 0)


# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------
_MODE_NOTICES = {
    "chat": "[dim]Chat mode — normal conversation and tools.[/dim]",
    "plan": ("[magenta]Plan mode — read-only until you approve. I'll investigate and propose a plan; "
             "then say 'build it' or /approve.[/magenta]"),
    "build": "[green]Build mode — plan, execute, verify.[/green]",
    "research": ("[blue]Research mode — every input becomes a deep-research task; the report stays "
                 "in this conversation.[/blue]"),
    "auto": ("[bold yellow]Auto mode — I'll run the task to completion without stopping for approval.[/bold yellow]\n"
             "[dim]Catastrophic system commands and sensitive files still stop; editing my own source "
             "still needs /selfedit. Shift+Tab cycles modes.[/dim]"),
}


def _set_mode(new_mode: str, *, quiet: bool = False) -> bool:
    """Switch mode centrally, so every entry point behaves the same."""
    global MODE
    canonical = modes.normalize(new_mode)
    if canonical is None:
        if not quiet:
            console.print(f"[yellow]Unknown mode '{new_mode}'. Options: {'|'.join(modes.MODE_ORDER)}[/yellow]")
        return False
    changed = canonical != MODE
    MODE = canonical
    if not quiet and changed:
        console.print(_MODE_NOTICES[canonical])
    elif not quiet and not changed:
        console.print(f"[dim]Already in {MODE} mode.[/dim]")
    return True


_GREETING_RE = re.compile(r"(?i)^(hi|hey|hello|yo|sup|morning|thanks|thank you|ok|okay|nice|good)[.!]*$")


def _set_focus(text: str, *, force: bool = False) -> None:
    """Anchor the session to the task the user actually asked for."""
    global SESSION_FOCUS
    text = " ".join(str(text or "").split())
    if _GREETING_RE.match(text):
        return
    if (force or not SESSION_FOCUS) and text and not text.startswith("[Harness]"):
        SESSION_FOCUS = text[:400]
        # A new task starts a new work log; the previous task's actions would
        # otherwise be injected as if they belonged to this one.
        WORK_LOG.clear()


def _research_turn(question: str) -> str:
    """Run deep research *inside* the main conversation.

    The old research-mode intercept ran a separate pipeline and never touched
    ``conversation`` — so switching to plan/build lost every finding. The user
    turn and the report are now recorded here, and the pre-research conversation
    is passed in as context so she stays on the current project.
    """
    _set_focus(question)
    conversation.append({"role": "user", "content": question})
    context = research.digest(conversation, drop_last_user=True)
    report_text, report_path = research.deep_research(
        question, model=MODEL, think=THINK, context=context)
    conversation.append({"role": "assistant",
                         "content": research.context_message(question, report_text, report_path)})
    TASK_NOTES.append(f"Deep research on {question!r} → {report_path}")
    _manage_context()
    console.print(Panel(report_text[:4000] + ("\n[...full report in file]" if len(report_text) > 4000 else ""),
                        title=f"Deep research — {report_path}", border_style="magenta"))
    if MODE == "research":
        console.print("[dim]The report is in this conversation — Shift+Tab to plan, or /mode plan, "
                      "and I'll keep the findings.[/dim]")
    return report_text


def _no_model_turn() -> str:
    """The user asked for a model turn while there is nothing to run."""
    console.print("[red]No model available, so I can't answer yet.[/red]")
    console.print("[dim]Install one with `ollama pull <model>`, then pick it with "
                  "/model <name> (in Void: :arwen model <name>).[/dim]")
    return ""


def chat(user_message: str, project_context: str = "") -> str:
    """One user turn through the agentic loop. Returns Arwen's final text."""
    if not _model_turn_ready():
        return _no_model_turn()
    if not modes.is_approval(user_message):
        new_task = bool(re.match(r"(?i)^(?:new task|new project)\s*[:\-]", user_message.strip()))
        _set_focus(user_message, force=new_task)

    # Research mode intercept: input becomes a deep-research task, recorded in
    # the main conversation so later modes inherit it.
    if MODE == "research":
        return _research_turn(user_message)

    # Plan-mode approval: "build it" / "go ahead" flips to build mode.
    if MODE == "plan" and modes.is_approval(user_message):
        _set_mode("build")
        user_message = _APPROVAL_MSG

    tools0, tokens0 = len(STATS["tool_calls"]), STATS["eval_tokens"]
    RAIL.begin()
    try:
        return _agent_loop(user_message, project_context)
    finally:
        RAIL.end(tools=len(STATS["tool_calls"]) - tools0,
                 tokens=STATS["eval_tokens"] - tokens0)
        _save_task_state()


def _agent_loop(user_message: str, project_context: str) -> str:
    """The tool loop for one turn; everything it shows goes on RAIL."""
    provider, mid = MODEL
    caps = llm.capabilities(MODEL)
    native = caps["tools"] if provider == "ollama" else True
    schema = build_ollama_tools() if native else None
    tool_names = set(TOOLS.keys())

    conversation.append({"role": "user", "content": user_message})

    last_text = ""
    empty_retries = 0
    verify_nudges = 0
    plan_nudge_sent = False
    plan_used = False
    plan_nudges = 0
    stall_nudges = 0
    unverified_edits = False
    limit_nudge_sent = False
    auto_nudges = 0
    transient_retries = 0
    reads: dict[str, int] = {}   # repeated reads this turn, for stall detection
    hard_limit = _max_tool_rounds()
    stretch = 0          # tool rounds since the last compact-and-continue
    total_rounds = 0     # tool rounds in this user turn

    while total_rounds < hard_limit:
        _manage_context()
        system_prompt = build_system_prompt(project_context, native=native)
        try:
            result = llm.chat_with_fallback(
                conversation, system_prompt, model=MODEL, think=THINK,
                tools_schema=schema, tool_names=tool_names,
                on_token=RAIL.token,
                on_thinking=RAIL.thinking,
            )
        except KeyboardInterrupt:
            RAIL.note("[yellow]Stopped — turn aborted.[/yellow]")
            return last_text
        except llm.LLMError as e:
            # A dropped connection is not a finished task: retry the same call
            # a couple of times before giving the turn up.
            if transient_retries < 2:
                transient_retries += 1
                STATS["nudges"].append("retry")
                RAIL.note(f"[yellow]Model error ({e}) — retrying "
                          f"{transient_retries}/2…[/yellow]")
                time.sleep(2)
                continue
            RAIL.note(f"[red]Model error: {e}[/red]")
            return last_text

        _accumulate_usage(result)
        usage = result.get("usage") or {}
        if usage.get("prompt"):
            STATS["context_tokens"] = usage["prompt"]
            STATS["context_len"] = len(conversation)      # measured before this assistant turn
            measured = _est_tokens(conversation)
            STATS["context_overhead"] = max(0, usage["prompt"] - measured)
        text = result["content"]
        calls = result["tool_calls"]
        last_text = text or last_text
        RAIL.ensure_line()

        # Assistant turn into history (neutral format, ids preserved)
        assistant_msg: dict = {"role": "assistant", "content": text}
        if result["raw_tool_calls"]:
            assistant_msg["tool_calls"] = [
                {"name": c["name"], "arguments": c.get("arguments") or {},
                 "id": c.get("id") or f"call_{i}"}
                for i, c in enumerate(result["raw_tool_calls"])
            ]
        conversation.append(assistant_msg)

        # Deterministic guards (no tool call came back)
        if not calls:
            if (not limit_nudge_sent and total_rounds >= 3
                    and _TOOL_LIMIT_RE.search(text or "")):
                limit_nudge_sent = True
                STATS["nudges"].append("tool-limit")
                RAIL.note("[dim]No fixed tool budget — telling her to continue.[/dim]")
                conversation.append({"role": "user", "content": _NO_LIMIT_NUDGE})
                continue
            if not text.strip() and empty_retries < 3:
                empty_retries += 1
                STATS["nudges"].append("empty")
                RAIL.note("[dim]Empty reply — asking again.[/dim]")
                remaining = _plan_remaining() if MODE in ("build", "auto") else []
                if remaining:
                    nudge = _EMPTY_PLAN_NUDGE.format(step=remaining[0]["step"])
                else:
                    nudge = _EMPTY_NUDGE
                conversation.append({"role": "user", "content": nudge})
                continue
            if unverified_edits and verify_nudges < 2:
                verify_nudges += 1
                STATS["nudges"].append("verify")
                nudge = _SELFEDIT_VERIFY_NUDGE if _safety.selfedit else _VERIFY_NUDGE
                RAIL.note("[dim]Changes not verified yet — proving them.[/dim]")
                conversation.append({"role": "user", "content": nudge})
                continue
            # Auto mode means "until done": don't let a permission question end it.
            if MODE == "auto" and auto_nudges < 2 and modes.asks_permission(text):
                auto_nudges += 1
                STATS["nudges"].append("auto-continue")
                RAIL.note("[dim]Auto mode — no need to ask; continuing.[/dim]")
                conversation.append({"role": "user", "content": _AUTO_CONTINUE_NUDGE})
                continue
            # The plan is the turn's definition of done. A reply with no tool call
            # while steps remain is a premature stop, not a finished task.
            remaining = _plan_remaining() if MODE in ("build", "auto") else []
            if remaining and plan_nudges < 6:
                plan_nudges += 1
                STATS["nudges"].append("plan-continue")
                RAIL.note(f"[dim]Plan has {len(remaining)} unfinished step(s) — continuing.[/dim]")
                steps = "\n".join(
                    f"- {s['step']} ({s.get('status', 'pending')})" for s in remaining[:8])
                conversation.append({"role": "user",
                                     "content": _PLAN_CONTINUE_NUDGE.format(steps=steps)})
                continue
            return text or last_text

        # Execute each tool call through the safety layer
        tool_results: list[tuple[str, str, str]] = []   # (name, text, call_id)
        for i, call in enumerate(calls):
            tool_name = call["tool"]
            tool_args = call.get("args", {}) or {}
            call_id = call.get("id") or result["raw_tool_calls"][i].get("id") or f"call_{i}"
            STATS["tool_calls"].append(tool_name)
            RAIL.tool(tool_name, tool_args)

            verdict, reason = _safety.check(MODE, tool_name, tool_args)
            if verdict == "allow" and MODE == "auto":
                auto_need = _safety.needs_confirmation(tool_name, tool_args)
                if auto_need:
                    STATS["auto_approved"].append(auto_need)
                    RAIL.note(f"[dim]auto-approved: {auto_need}[/dim]")
            if verdict == "blocked":
                result_text = f"[Blocked] {reason}"
            elif verdict == "confirm" and not _confirm(reason):
                result_text = "User declined to run this. Adjust the approach or ask how to proceed."
            else:
                result_text = redact(execute_tool(tool_name, tool_args))
                if tool_name in ("edit_file", "write_file") and not result_text.startswith("Error"):
                    unverified_edits = True
                elif tool_name in ("run_shell", "run_python"):
                    unverified_edits = False
                if tool_name == "update_plan":
                    plan_used = True
                if not (tool_name in ("write_file", "edit_file")
                        and result_text.startswith("Error")):
                    _log_work(tool_name, tool_args, result_text)
                if tool_name == "read_file":
                    key = str(tool_args.get("path") or "")
                    reads[key] = reads.get(key, 0) + 1
                elif (tool_name in ("write_file", "edit_file")
                      and not result_text.startswith("Error")):
                    reads.clear()      # a change can legitimately require a re-read

            RAIL.result(result_text, failed=ui.looks_failed(result_text))
            tool_results.append((tool_name, result_text, call_id))

        # Feed results back in the right format for this model
        if native:
            for tool_name, result_text, call_id in tool_results:
                conversation.append({"role": "tool", "content": result_text,
                                     "tool_name": tool_name, "tool_call_id": call_id})
        else:
            joined = "\n\n".join(f"[Tool: {n}] Result:\n{r}" for n, r, _ in tool_results)
            conversation.append({"role": "user",
                                 "content": f"[Tool results — use these to continue your work]\n\n{joined}"})

        total_rounds += 1
        stretch += 1

        # Repeated reads are the signature of a lost thread (usually after a
        # compaction). The work log already holds the answer; say so once.
        if stall_nudges < 2 and reads and max(reads.values()) >= 3:
            worst = max(reads, key=lambda k: reads[k])
            stall_nudges += 1
            STATS["nudges"].append("stall")
            RAIL.note("[dim]Repeated reads — re-anchoring on the plan.[/dim]")
            conversation.append({
                "role": "user",
                "content": _STALL_NUDGE.format(what=f"read {worst or 'the same file'} "
                                                    f"{reads[worst]} times")})
            reads.clear()

        # Build/auto mode: multi-step work should carry a plan
        if MODE in ("build", "auto") and not plan_used and not plan_nudge_sent and total_rounds >= 2:
            plan_nudge_sent = True
            STATS["nudges"].append("plan")
            conversation.append({"role": "user", "content": _PLAN_NUDGE})

        # Long tasks don't stop at the round limit: a short continue note keeps
        # the model moving, and auto-compaction handles the context when needed.
        if stretch >= MAX_TOOL_ROUNDS and total_rounds < hard_limit:
            stretch = 0
            STATS["nudges"].append("stretch")
            RAIL.note("[dim]Long task — continuing.[/dim]")
            conversation.append({"role": "user", "content": _CONTINUE_NUDGE})

    STATS["hit_round_limit"] = True
    RAIL.note(f"[yellow]Reached the hard tool-round limit ({hard_limit}) — wrapping up. "
              "Set max_tool_rounds higher in config.json if this task needs more.[/yellow]")
    # Ask for a final report without tools, so the turn never ends mid-action.
    try:
        _manage_context()
        conversation.append({"role": "user", "content": _WRAPUP_NUDGE})
        wrap = llm.chat_with_fallback(
            conversation, build_system_prompt(project_context, native=native),
            model=MODEL, think="off", tools_schema=None, tool_names=set(),
            on_token=RAIL.token,
        )
        _accumulate_usage(wrap)
        if (wrap["content"] or "").strip():
            last_text = wrap["content"]
            conversation.append({"role": "assistant", "content": wrap["content"]})
        RAIL.ensure_line()
    except (llm.LLMError, KeyboardInterrupt):
        pass
    return last_text


def btw_chat(question: str) -> str:
    """/btw side channel — separate context, no tools, quick honest answers."""
    if not _model_turn_ready():
        return _no_model_turn()
    provider, mid = MODEL
    btw_model = config.parse_model(_cfg["btw_model"]) if _cfg.get("btw_model") else MODEL
    btw_history.append({"role": "user", "content": question})
    btw_system = (
        f"{_persona()}\n\nThe user is asking a quick side question while you're working on something "
        "else. Answer concisely and helpfully. This is a separate context from the main conversation — "
        "don't reference the main task."
    )
    rail = ui.Rail(colour=ui.EMBER)
    rail.begin()
    try:
        result = llm.chat_with_fallback(btw_history, btw_system, model=btw_model, think="low",
                                        on_token=rail.token)
        _accumulate_usage(result)
    except llm.LLMError as e:
        rail.note(f"[red]Side channel error: {e}[/red]")
        rail.end()
        return ""
    rail.end(tokens=(result.get("usage") or {}).get("eval", 0))
    response = result["content"]
    if response:
        btw_history.append({"role": "assistant", "content": response})
        if len(btw_history) > 20:
            btw_history[:] = btw_history[-16:]
    return response


# ---------------------------------------------------------------------------
# Slash commands
# ---------------------------------------------------------------------------
def _announce_model() -> None:
    """After a model switch: say plainly when it can't run."""
    global MODEL_STATE
    if _model_ok():
        MODEL_STATE = "ok"
        return
    MODEL_STATE = "missing"
    console.print("[red]That model isn't available right now.[/red] Arwen won't "
                  "answer until it is installed (`ollama pull <model>`) or the "
                  "gateway responds.")


def _model_label(model: tuple[str, str]) -> str:
    provider, mid = model
    if provider == "9router":
        return "via 9router"
    caps = llm.capabilities(model)
    bits = ["native tools" if caps["tools"] else "prompt tools"]
    if caps["thinking"]:
        bits.append("thinking")
    return ", ".join(bits)


def _save_cfg(**changes) -> None:
    _cfg.update(changes)
    config.save(_cfg)


def _display_models(models: list) -> None:
    ollama_models = [m for m in models if m[0] == "ollama"]
    router_models = [m for m in models if m[0] == "9router"]
    current = config.format_model(*MODEL)

    console.print(f"[bold]Local (Ollama)[/bold] [dim]{_cfg['ollama_url']}[/dim]")
    for prov, mid in ollama_models:
        is_current = (prov, mid) == MODEL
        is_default = (prov, mid) == DEFAULT_MODEL
        marker = "[green]●[/green]" if is_current else " "
        star = " [dim]★ default & fallback[/dim]" if is_default else ""
        console.print(f"  {marker} {mid}  [dim]({_model_label((prov, mid))})[/dim]{star}")
    if router_models:
        console.print(f"[bold]9router[/bold] [dim]{_cfg['router_url']} — requests leave this machine[/dim]")
        for prov, mid in router_models:
            marker = "[green]●[/green]" if (prov, mid) == MODEL else " "
            console.print(f"  {marker} {mid}")
    else:
        note = "9router unreachable" if _cfg["router_key"] else "9router not connected — /9router to add a key"
        console.print(f"[bold]9router[/bold] [dim]{note}[/dim]")

    console.print(f"\n[dim]Current: {current}  ·  thinking: {THINK}  ·  switch: /model <name>  ·  reset: /model default[/dim]")


def _resolve_model_arg(arg: str, models: list):
    """Exact 'provider:id' first, then bare id across both pools. → model | list | None"""
    for prov, mid in models:
        if arg == f"{prov}:{mid}":
            return (prov, mid)
    exact = [(p, m) for p, m in models if m == arg]
    if len(exact) == 1:
        return exact[0]
    cands = [(p, m) for p, m in models if m.startswith(arg) or arg in m]
    if len(cands) == 1:
        return cands[0]
    return exact or cands or None


def _router_status() -> None:
    key_state = "set (stored owner-only)" if _cfg["router_key"] else "not set"
    console.print(f"9router URL: {_cfg['router_url']}")
    console.print(f"API key: {key_state}")
    console.print("[dim]/9router url <url> · /9router key (hidden prompt) · /9router test[/dim]")


def handle_command(cmd: str, project_context: str) -> bool:
    global MODEL, THINK, MODE, SESSION_FOCUS
    parts = cmd.strip().split(maxsplit=1)
    command = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if command in ("/quit", "/exit", "/q"):
        console.print(ui.farewell())
        sys.exit(0)

    elif command == "/help":
        console.print(Panel(
            "[bold]Talk[/bold] to Arwen normally — tools are used automatically.\n\n"
            "[bold]Modes[/bold]   Shift+Tab cycles · /mode chat|plan|build|research|auto\n"
            "  plan = read-only until you approve ('build it' or /approve)\n"
            "  auto = run the task to completion without stopping for approval\n"
            "  /plan /build /research /auto /chat   switch directly (with a task: switch + run)\n"
            "  /research <question>  deep-research, cited report kept in this conversation\n\n"
            "[bold]Reasoning[/bold]\n"
            "  /think off|low|medium|high   (default: high)\n\n"
            "[bold]Model[/bold]\n"
            "  /model            list local + 9router models\n"
            "  /model <name>     switch (saved)\n"
            "  /model default    reset to the local 35B\n"
            "  /9router [url|key|test]      connect your 9router key\n\n"
            "[bold]Voice[/bold]\n"
            "  /voice                 status\n"
            "  /voice on|off          spoken replies (saved)\n"
            "  /voice <name>          switch voice (heart, lily, /voice list)\n"
            "  /voice studio|kokoro   expressive engine / the light one\n"
            "  /voice stop|test       barge-in / hear the current voice\n"
            "  /listen                speak a command (records till you go quiet)\n"
            "  /listen ptt|wake|off   input mode: push-to-talk / 'Arwen' wake word / off\n"
            "  F9                     push-to-talk toggle (pauses wake listening while held)\n"
            "  /mic \\[secs]           mic check: level meter + what she heard\n\n"
            "[bold]Side channel[/bold]\n"
            "  /btw <question>   quick question, separate context\n"
            "  /clearbtw         clear the side channel\n\n"
            "[bold]Agents & skills[/bold]\n"
            "  /subagent <task>          fresh-context subagent\n"
            "  /skill                    list skills\n"
            "  /skill <name>             load and follow a skill\n"
            "  /skill import <path|url>  import a skill\n"
            "  /selfedit <what & why>    let Arwen edit her own source\n"
            "  /selfedit status|off|rollback\n\n"
            "[bold]Memory[/bold]\n"
            "  /remember <fact>   save a durable fact\n"
            "  /memory            show user memory\n\n"
            "[bold]Project[/bold]\n"
            "  /plan              current task plan\n"
            "  /scan \\[dir]       project scan\n"
            "  /index <dir> \\[types]  RAG index\n"
            "  /search <q>        RAG search\n"
            "  /clearindex        clear the RAG index\n\n"
            "[bold]Look[/bold]\n"
            "  /theme             list skins (stardrift · widow · fernlight)\n"
            "  /theme <name>|auto|next   switch (saved; auto follows the desktop theme)\n\n"
            "[bold]Session[/bold]\n"
            "  /clear  reset   /save \\[name]   /load \\[name]\n"
            "  /resume           restore this directory's last plan + work log\n"
            "  /focus \\[task|clear]   what this session is working on (survives mode switches)\n"
            "  /compact          summarize older turns now (auto when the window fills)\n"
            "  /context          context usage and compaction state\n"
            "  /quit",
            title="Arwen — Help", border_style="cyan",
        ))
        return True

    elif command == "/model":
        models, note = llm.list_models()
        if not arg:
            _display_models(models)
            if note:
                console.print(f"[dim]{note}[/dim]")
            return True
        if arg.lower() in ("default", "reset"):
            MODEL = DEFAULT_MODEL
            _save_cfg(model=config.format_model(*MODEL))
            _invalidate_model_check()
            console.print(f"[green]Reset to the local default: {config.format_model(*MODEL)}[/green] [dim](saved)[/dim]")
            _announce_model()
            return True
        if not models:
            console.print("[red]No models available — is Ollama running?[/red]")
            return True
        match = _resolve_model_arg(arg, models)
        if isinstance(match, list) and match:
            console.print(f"[yellow]Ambiguous — matches: {', '.join(config.format_model(*m) for m in match[:8])}[/yellow]")
            return True
        if not match:
            console.print(f"[red]No model matching '{arg}'. Pull it first:[/red] ollama pull \"{arg}\"")
            return True
        prev_provider = MODEL[0]
        MODEL = match
        _save_cfg(model=config.format_model(*MODEL))
        _invalidate_model_check()
        console.print(f"[green]Switched to {config.format_model(*MODEL)}[/green] "
                      f"[dim]({_model_label(MODEL)}) — saved as default[/dim]")
        _announce_model()
        # The privacy boundary only changes when crossing local -> router;
        # router -> router hops keep the same posture, no need to repeat it.
        if MODEL[0] == "9router" and prev_provider != "9router":
            console.print("[yellow]Heads up: turns on this model leave your machine through 9router.[/yellow]")
        return True

    elif command == "/voice":
        sub = arg.strip().lower()
        cfg = voice_mod.load_config()
        vid = cfg.get("default", "heart")
        vinfo = voice_mod.voice_spec(cfg, vid)

        if not sub or sub == "status":
            state = "[green]on[/green]" if cfg.get("enabled") else "[dim]off[/dim]"
            console.print(f"Voice: {state} — {vid} ({vinfo['persona']})")
            fb = getattr(VOICE, "fallback_reason", None)
            note = f" · [yellow]fallback: {fb}[/yellow]" if fb else ""
            console.print(f"[dim]favorites: {', '.join(cfg.get('favorites', []))} · "
                          f"engine: {cfg.get('engine')}{note} · "
                          f"/voice on|off|stop|list|test|studio|<name>[/dim]")
        elif sub in ("on", "off"):
            cfg["enabled"] = sub == "on"
            voice_mod.save_config(cfg)
            VOICE.cfg = cfg
            console.print(f"[green]Voice {sub}.[/green]")
            if cfg["enabled"]:
                if cfg.get("engine") == "chatterbox-turbo":
                    VOICE.prewarm()             # studio load is slow; start it before the first word
                VOICE.say(f"Voice on. You are now speaking with {vid}.")
        elif sub == "stop":
            VOICE.stop()
            console.print("[dim]Playback stopped.[/dim]")
        elif sub == "list":
            for v, info in voice_mod.VOICES.items():
                mark = "→" if v == vid else " "
                console.print(f" {mark} {v:9s} speed={info['speed']:<4} {info['lang']}  {info['persona']}")
        elif sub == "test":
            was, VOICE.cfg["enabled"] = VOICE.cfg.get("enabled"), True
            VOICE.say("All twelve tests pass. I checked twice, because the first time "
                      "felt suspiciously optimistic.")
            VOICE.flush()
            VOICE.cfg["enabled"] = was
        elif sub in ("studio", "kokoro"):
            # studio = Chatterbox-Turbo on CUDA (real emotion), spoken through the
            # scratch-venv worker; it falls back to Kokoro by itself when the GPU
            # budget refuses, never breaking chat.
            if sub == "studio" and not voice_mod.studio_available():
                console.print("[red]no studio install visible — the scratch venv "
                              "(~/.cache/arwen/scratch-tts) isn't there. Staying on Kokoro.[/red]")
            else:
                if VOICE.engine is not None and hasattr(VOICE.engine, "release"):
                    VOICE.engine.release()             # /voice kokoro frees the studio VRAM
                cfg["engine"] = "chatterbox-turbo" if sub == "studio" else "kokoro-82M"
                voice_mod.save_config(cfg)
                VOICE.cfg = cfg
                VOICE.engine = None                 # rebuild at the next sentence
                VOICE.fallback_reason = None
                console.print(f"[green]Engine set to {cfg['engine']}.[/green] "
                              f"[dim](takes effect on the next spoken sentence)[/dim]")
                if sub == "studio":
                    VOICE.prewarm()                 # absorb the torch import + load now
                    VOICE.say("Studio voice engaged. Now I can really act.")
        elif sub in voice_mod.VOICES:
            if sub == vid:
                console.print(f"[yellow]{sub} is already the voice.[/yellow]")
            else:
                cfg = voice_mod.set_default(sub)
                VOICE.cfg = cfg
                persona = voice_mod.voice_spec(cfg, sub)["persona"]
                console.print(f"[green]Voice set to {sub}[/green] [dim]({persona}) — saved[/dim]")
                VOICE.say(f"Voice set to {sub}.")
        else:
            console.print(f"[yellow]Unknown voice '{sub}'.[/yellow] [dim]/voice list[/dim]")
        return True

    elif command == "/listen":
        # Voice input. Modes: ptt (push-to-talk, default), wake (passive listening
        # for "Arwen"), off. Modes persist in voice.json.
        sub = arg.strip().lower()
        vcfg = voice_mod.load_config()
        mode = vcfg.get("activation", "ptt")
        if sub in ("ptt", "push", "manual"):
            vcfg["activation"] = "ptt"
            voice_mod.save_config(vcfg)
            if EARS.listening and mode == "wake":
                EARS.stop()
            mode = "ptt"
            console.print("[green]Voice input: push-to-talk[/green] [dim](/listen to speak)[/dim]")
        elif sub == "wake":
            vcfg["activation"] = "wake"
            voice_mod.save_config(vcfg)
            mode = "wake"
            if not EARS.listening:
                EARS.mode = "wake"
                if not EARS.start():
                    console.print(f"[red]Can't start the mic:[/red] {EARS._error or 'no capture device'}")
                    return True
            console.print("[green]Wake mode on — passive listening for "
                          f"{', '.join(chr(39)+w+chr(39) for w in EARS.wake_words)}.[/green] "
                          "[dim]Mic stays open; /listen off to stop.[/dim]")
        elif sub == "off":
            vcfg["activation"] = "off"
            voice_mod.save_config(vcfg)
            if EARS.listening:
                EARS.stop()
            console.print("[green]Voice input off.[/green]")
            return True
        elif sub == "test":
            if not EARS.start():
                console.print(f"[red]Can't start the mic:[/red] {EARS._error or 'no capture device'}")
                return True
            console.print("[cyan]🎙 Say something — auto-stops after silence[/cyan]")
            try:
                text = EARS.wait(timeout=120)
            except RuntimeError as e:
                console.print(f"[red]{e}[/red]")
                return True
            console.print(f"[cyan]You said:[/cyan] {text or '(nothing captured)'}")
            return True
        elif sub:
            console.print("[yellow]/listen ptt|wake|off|test[/yellow]")
            return True

        if mode == "ptt":
            # one-shot push-to-talk: record until silence, run what was said
            if EARS.listening:
                console.print("[yellow]Already listening.[/yellow]")
                return True
            EARS.mode = "ptt"
            EARS.one_shot = True
            if not EARS.start():
                console.print(f"[red]Can't start the mic:[/red] {EARS._error or 'no capture device'}")
                return True
            console.print("[cyan]🎙 Listening — speak, then go quiet (auto-stops)[/cyan]")
            try:
                text = EARS.wait(timeout=120)
            except RuntimeError as e:
                console.print(f"[red]{e}[/red]")
                return True
            if not text:
                console.print("[dim]Nothing said.[/dim]")
                return True
            console.print(f"[cyan]You said:[/cyan] {text}")
            run_turn(text, project_context)
        else:
            state = "listening" if EARS.listening else "idle"
            console.print(f"Voice input: [bold]{mode}[/bold] — {state}. "
                          "[dim]/listen ptt|wake|off|test[/dim]")
        return True

    elif command == "/theme":
        choice = arg.lower()
        if not choice or choice == "list":
            desk = ui.desktop_theme()
            saved = _cfg.get("theme", "auto")
            for name, sk in ui.SKINS.items():
                on = "▸" if name == ui.SKIN.name else " "
                line = Text(f"  {on} {name:<10} ")
                line.append_text(ui.swatch(sk))
                line.append(f"  {sk.blurb}", style=sk.muted)
                console.print(line)
            console.print(f"  [dim]saved: {saved}"
                          f"{f'  (auto → desktop theme {desk})' if desk and saved == 'auto' else ''}"
                          "  ·  /theme <name>|auto|next[/dim]")
            return True
        names = list(ui.SKINS)
        if choice == "next":
            choice = names[(names.index(ui.SKIN.name) + 1) % len(names)]
        if choice != "auto" and choice not in ui.SKINS:
            console.print(f"[yellow]Unknown theme '{choice}'. Pick: {', '.join(names)}, auto[/yellow]")
            return True
        _cfg["theme"] = choice
        config.save(_cfg)
        ui.apply(choice)
        banner(project_context)
        return True

    elif command == "/mic":
        _mic_check(float(arg) if arg.replace(".", "", 1).isdigit() else 4.0)
        return True

    elif command == "/9router":
        sub = arg.split(maxsplit=1)
        subcmd = (sub[0] or "status").lower() if arg else "status"
        subarg = sub[1].strip() if len(sub) > 1 else ""
        if subcmd == "url":
            if not subarg:
                console.print("[yellow]Usage: /9router url http://host:port[/yellow]")
                return True
            _save_cfg(router_url=subarg.rstrip("/"))
            console.print(f"[green]9router URL saved: {_cfg['router_url']}[/green]")
        elif subcmd == "key":
            key = subarg
            if not key:
                try:
                    from prompt_toolkit import prompt as pt_prompt
                    key = pt_prompt("9router API key (hidden): ", is_password=True).strip()
                except (EOFError, KeyboardInterrupt):
                    key = ""
            if not key:
                console.print("[yellow]No key given.[/yellow]")
                return True
            _save_cfg(router_key=key)
            console.print("[green]API key saved (owner-only, redacted from all output).[/green]")
        elif subcmd == "test":
            models, note = llm.list_models()
            if note and not models:
                console.print(f"[red]{note}[/red]")
            elif models:
                router_models = [m for m in models if m[0] == "9router"]
                console.print(f"[green]9router reachable — {len(router_models)} models:[/green]")
                for _, mid in router_models[:30]:
                    console.print(f"  {mid}")
            else:
                console.print("[red]9router returned no models.[/red]")
        else:
            _router_status()
        return True

    elif command == "/think":
        levels = ("off", "low", "medium", "high")
        if not arg:
            console.print(f"Thinking level: [bold]{THINK}[/bold]  [dim](options: {'|'.join(levels)})[/dim]")
            return True
        level = arg.lower().strip()
        if level not in levels:
            console.print(f"[yellow]Unknown level '{arg}'. Options: {'|'.join(levels)}[/yellow]")
            return True
        THINK = level
        _save_cfg(think=THINK)
        console.print(f"[green]Thinking level: {THINK}[/green] [dim](saved)[/dim]")
        return True

    elif command == "/mode":
        if not arg:
            lines = [f"Mode: [bold]{MODE}[/bold]  [dim](Shift+Tab cycles)[/dim]"]
            for m in modes.MODE_ORDER:
                mark = "→" if m == MODE else " "
                lines.append(f"  {mark} {m:8s} {modes.MODE_DESCRIPTIONS[m]}")
            console.print("\n".join(lines))
            return True
        first, _, rest = arg.partition(" ")
        if _set_mode(first):
            if rest.strip():
                run_turn(rest.strip(), project_context)
        return True

    elif command == "/plan" and arg.strip().lower() in ("show", "status", "current"):
        console.print(Panel(render_plan(), title="Current Plan", border_style="magenta"))
        return True

    elif command in ("/plan", "/build", "/chat") or (
            command == "/research" and not arg):
        # Mode shortcuts: /plan, /build, /chat; /research with no question
        # switches to research mode. With a task, switch *and* run it.
        target = command[1:]
        _set_mode(target)
        if arg:
            run_turn(arg, project_context)
        return True

    elif command == "/auto":
        # /auto off returns to chat; /auto <task> switches and starts at once.
        if arg.strip().lower() in ("off", "on"):
            _set_mode("chat" if arg.strip().lower() == "off" else "auto")
            return True
        _set_mode("auto")
        if arg:
            run_turn(arg, project_context)
        return True

    elif command == "/approve":
        if MODE != "plan":
            console.print("[yellow]Not in plan mode — nothing to approve.[/yellow]")
            return True
        _set_mode("build", quiet=True)
        console.print("[green]Plan approved — build mode.[/green]")
        chat(_APPROVAL_MSG, project_context)
        return True

    elif command == "/research":
        if not arg:
            console.print("[yellow]Usage: /research <question>[/yellow]")
            return True
        console.print(Panel(f"[italic]{arg}[/italic]", title="deep research", border_style="magenta", title_align="left"))
        _research_turn(arg)
        return True

    elif command == "/subagent":
        if not arg:
            console.print("[yellow]Usage: /subagent <task>[/yellow]")
            return True
        console.print(Panel(f"[italic]{arg}[/italic]", title="subagent (general)", border_style="cyan", title_align="left"))
        report = subagents.run_subagent(arg, role="general", model=MODEL)
        console.print(Panel(report, title="subagent report", border_style="cyan"))
        return True

    elif command == "/skill":
        if not arg:
            console.print("[bold]Skills[/bold]")
            for line in skills.list_lines(WORK_DIR):
                console.print(line)
            console.print("[dim]/skill <name> to use one · /skill import <path|url> · /skill show <name> · /skill remove <name>[/dim]")
            return True
        sub = arg.split(maxsplit=1)
        subcmd, subarg = sub[0].lower(), (sub[1].strip() if len(sub) > 1 else "")
        if subcmd == "import":
            if not subarg:
                console.print("[yellow]Usage: /skill import <path-or-url>[/yellow]")
                return True
            console.print(f"[dim]{skills.import_skill(subarg)}[/dim]")
            return True
        if subcmd == "show":
            if not subarg:
                console.print("[yellow]Usage: /skill show <name>[/yellow]")
                return True
            console.print(Panel(skills.instructions(subarg, WORK_DIR), title=f"skill: {subarg}", border_style="cyan"))
            return True
        if subcmd == "remove":
            if not subarg:
                console.print("[yellow]Usage: /skill remove <name>[/yellow]")
                return True
            console.print(f"[dim]{skills.remove_skill(subarg, WORK_DIR)}[/dim]")
            return True
        if subcmd == "list":
            for line in skills.list_lines(WORK_DIR):
                console.print(line)
            return True
        # bare name: load and follow the skill
        if not skills.load_all(WORK_DIR).get(subcmd):
            console.print(f"[yellow]No skill named '{subcmd}'. /skill lists what's available.[/yellow]")
            return True
        console.print(f"[green]Loading skill '{subcmd}'.[/green]")
        chat(f"Use the '{subcmd}' skill for this task. Load it with load_skill, then follow it.",
             project_context)
        return True

    elif command == "/selfedit":
        sub = arg.split(maxsplit=1)
        subcmd = (sub[0] or "").lower()
        subarg = sub[1].strip() if len(sub) > 1 else ""

        if subcmd in ("", "status"):
            g = _safety.selfedit
            if not g:
                console.print("[dim]Self-edit is OFF. Grant it with: /selfedit <what & why>[/dim]")
                console.print("[dim]While active, Arwen may edit her own source; she must run the test suite "
                              "after each change. /selfedit off ends it · /selfedit rollback undoes everything.[/dim]")
            else:
                console.print(f"[yellow]Self-edit ACTIVE[/yellow] — {g['description']}")
                console.print(f"[dim]Pre-edit snapshot: {g['pre_hash'][:12]} · /selfedit off · /selfedit rollback[/dim]")
                diff = subprocess.run(["git", "diff", "--stat", "HEAD"], cwd=REPO,
                                       capture_output=True, text=True, timeout=10)
                if diff.stdout.strip():
                    console.print(f"[dim]{diff.stdout.strip()}[/dim]")
            return True

        elif subcmd == "off":
            if _safety.revoke_selfedit():
                console.print("[green]Self-edit grant revoked.[/green]")
            else:
                console.print("[dim]No active grant.[/dim]")
            return True

        elif subcmd == "rollback":
            g = _safety.selfedit
            if not g:
                console.print("[yellow]No active grant — nothing to roll back. "
                              "To undo an old self-edit, use git directly.[/yellow]")
                return True
            console.print(f"[bold yellow]This resets {REPO} hard to {g['pre_hash'][:12]} — "
                           "all self-edit changes are discarded.[/bold yellow]")
            try:
                ans = input("  Roll back? [y/N] ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                ans = ""
            if ans in ("y", "yes"):
                r = subprocess.run(["git", "reset", "--hard", g["pre_hash"]],
                                   cwd=REPO, capture_output=True, text=True, timeout=30)
                if r.returncode == 0:
                    _safety.revoke_selfedit()
                    console.print(f"[green]Rolled back to {g['pre_hash'][:12]}; grant revoked.[/green]")
                else:
                    console.print(f"[red]git reset failed: {r.stderr.strip() or r.stdout.strip()}[/red]")
            else:
                console.print("[dim]Kept the changes.[/dim]")
            return True

        # --- grant: /selfedit <what & why> ---
        if not subarg or len(subarg) < 8:
            console.print("[yellow]Describe the change you're granting: /selfedit <what & why>[/yellow]")
            console.print("[dim]Example: /selfedit add a /compact command to the REPL[/dim]")
            return True
        if not (REPO / ".git").exists():
            console.print("[red]Arwen's repo has no git history — rollback wouldn't work, so no grant.[/red]")
            return True
        status = subprocess.run(["git", "status", "--porcelain"], cwd=REPO,
                                 capture_output=True, text=True, timeout=10)
        dirty = [l for l in status.stdout.splitlines() if l.strip() and not l.startswith("??")]
        if dirty:
            console.print("[red]The repo has uncommitted changes — commit or stash them first.[/red]")
            console.print("[dim]Rollback must never be able to destroy your work-in-progress.[/dim]")
            return True
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO,
                              capture_output=True, text=True, timeout=10)
        if head.returncode != 0:
            console.print("[red]Could not read git HEAD — no grant.[/red]")
            return True
        _safety.grant_selfedit(subarg, head.stdout.strip())
        console.print(Panel(
            f"[yellow]Self-edit GRANTED[/yellow] — {subarg}\n\n"
            f"[dim]Snapshot for rollback: {head.stdout.strip()[:12]}\n"
            "She may now edit her own source without per-write confirmation.\n"
            "Protocol enforced: test suite after each change (her guardrail behavior is\n"
            "asserted by the suite), conventional commit at the end.\n"
            "Her running process keeps the old code in memory — restart to load changes.\n\n"
            "/selfedit status · /selfedit off · /selfedit rollback[/dim]",
            title="self-edit", border_style="yellow",
        ))
        return True

    elif command == "/btw":
        if not arg:
            console.print("[yellow]Usage: /btw <your quick question>[/yellow]")
            return True
        console.print(Panel(f"[italic]{arg}[/italic]", title="btw", border_style="yellow", title_align="left"))
        btw_chat(arg)
        console.print("[dim]─── back to main context ───[/dim]")
        return True

    elif command == "/clearbtw":
        btw_history.clear()
        console.print("[dim]Side channel cleared.[/dim]")
        return True

    elif command == "/remember":
        if not arg:
            console.print("[yellow]Usage: /remember <fact>[/yellow]")
            return True
        console.print(f"[dim]{memory.remember(arg, 'user', WORK_DIR)}[/dim]")
        return True

    elif command == "/memory":
        console.print(Panel(memory.show_user_memory(), title="user memory", border_style="blue"))
        return True

    elif command == "/scan":
        console.print(Panel(scan_project(arg or "."), title="Project Scan", border_style="green"))
        return True

    elif command == "/focus":
        if not arg:
            console.print(f"Session focus: [bold]{SESSION_FOCUS or '(none)'}[/bold]")
            console.print("[dim]/focus <task> sets it · /focus clear clears it[/dim]")
            return True
        if arg.strip().lower() in ("clear", "off", "reset"):
            SESSION_FOCUS = ""
            console.print("[dim]Session focus cleared.[/dim]")
        else:
            SESSION_FOCUS = " ".join(arg.split())[:400]
            console.print(f"[green]Session focus:[/green] {SESSION_FOCUS}")
        return True

    elif command == "/resume":
        if _load_task_state():
            console.print(f"[green]Resumed task state:[/green] "
                          f"{len(tools_mod.PLAN)} plan step(s), {len(WORK_LOG)} logged action(s).")
            console.print(render_plan())
            if SESSION_FOCUS:
                console.print(f"[dim]Focus: {SESSION_FOCUS}[/dim]")
        else:
            console.print("[dim]No saved task state for this directory (or it expired).[/dim]")
        return True

    elif command == "/clear":
        conversation.clear()
        TASK_NOTES.clear()
        WORK_LOG.clear()
        tools_mod.PLAN.clear()
        try:
            _task_state_path().unlink()
        except OSError:
            pass
        SESSION_FOCUS = ""
        STATS["context_tokens"] = 0
        STATS["context_len"] = -1
        STATS["compact_cooldown"] = 0
        if _safety.revoke_selfedit():
            console.print("[dim]Main conversation, scratchpad, and self-edit grant cleared.[/dim]")
        else:
            console.print("[dim]Main conversation and scratchpad cleared.[/dim]")
        return True

    elif command == "/compact":
        if not conversation:
            console.print("[dim]Nothing to compact yet.[/dim]")
            return True
        console.print("[dim]Summarizing older turns...[/dim]")
        stats = _compact_context(force=True)
        if not stats:
            console.print("[dim]Not enough history to compact (keeping the recent messages).[/dim]")
        else:
            STATS["compactions"] = STATS.get("compactions", 0) + 1
            console.print(f"[dim]{_compact_summary(stats)}[/dim]")
        return True

    elif command == "/save":
        filename = arg or f"conversation_{datetime.now():%Y%m%d_%H%M%S}.json"
        path = CACHE_DIR / filename
        data = {"conversation": conversation, "btw_history": btw_history, "notes": TASK_NOTES,
                "work_log": WORK_LOG, "plan": tools_mod.PLAN,
                "work_dir": WORK_DIR, "model": config.format_model(*MODEL), "think": THINK,
                "focus": SESSION_FOCUS}
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        os.chmod(path, 0o600)
        console.print(f"[dim]Saved to {path}[/dim]")
        return True

    elif command == "/load":
        if not arg:
            saves = sorted(CACHE_DIR.glob("conversation_*.json"))
            if saves:
                console.print("[dim]Available saves:[/dim]")
                for s in saves[-10:]:
                    console.print(f"  {s.name}")
            else:
                console.print("[dim]No saved conversations.[/dim]")
            return True
        path = CACHE_DIR / arg
        if path.exists():
            with open(path) as f:
                data = json.load(f)
            SESSION_FOCUS = ""
            if isinstance(data, list):
                conversation.clear()
                conversation.extend(data)
            else:
                conversation.clear()
                conversation.extend(data.get("conversation", []))
                btw_history.clear()
                btw_history.extend(data.get("btw_history", []))
                TASK_NOTES.clear()
                TASK_NOTES.extend(data.get("notes", []))
                WORK_LOG.clear()
                WORK_LOG.extend(data.get("work_log", []))
                tools_mod.PLAN.clear()
                tools_mod.PLAN.extend(data.get("plan", []))
                STATS["context_tokens"] = 0
                STATS["context_len"] = -1
                STATS["compact_cooldown"] = 0
                if data.get("model"):
                    MODEL = config.parse_model(data["model"])
                if data.get("think"):
                    THINK = data["think"]
                if data.get("focus"):
                    SESSION_FOCUS = data["focus"]
            # Re-anchor the task from the loaded conversation if the save had none.
            if not SESSION_FOCUS:
                for msg in conversation:
                    if msg.get("role") == "user" and not str(msg.get("content", "")).startswith("[Harness]"):
                        _set_focus(msg.get("content", ""))
                        break
            console.print(f"[dim]Loaded {len(conversation)} messages.[/dim]")
        else:
            console.print(f"[red]Not found: {path}[/red]")
        return True

    elif command == "/index":
        if not arg:
            console.print("[yellow]Usage: /index <directory> [file_types][/yellow]")
            console.print("[dim]Example: /index . py,js,md[/dim]")
            return True
        idx_parts = arg.split(maxsplit=1)
        result = rag_index(idx_parts[0], idx_parts[1] if len(idx_parts) > 1 else "")
        console.print(f"[dim]{result}[/dim]")
        return True

    elif command == "/search":
        if not arg:
            console.print("[yellow]Usage: /search <query>[/yellow]")
            return True
        console.print(Panel(rag_search(arg)[:3000], title="RAG Search", border_style="blue"))
        return True

    elif command == "/clearindex":
        console.print(f"[dim]{rag_clear()}[/dim]")
        return True

    elif command == "/context":
        n = len(conversation)
        tokens_est = _live_tokens()
        budget = _context_budget()
        pct = (tokens_est / budget * 100) if budget else 0
        auto = "on" if _cfg.get("auto_compact", True) else "off"
        console.print(f"[dim]Main: {n} messages (~{tokens_est} prompt tokens, {pct:.0f}% of the "
                      f"~{budget}-token compact budget) | auto-compact: {auto} | "
                      f"compactions: {STATS.get('compactions', 0)} | "
                      f"round cap: {_max_tool_rounds()} | "
                      f"BTW: {len(btw_history)} | scratchpad: {len(TASK_NOTES)} notes | "
                      f"plan: {len(tools_mod.PLAN)} steps ({len(_plan_remaining())} open) | "
                      f"work log: {len(WORK_LOG)} | "
                      f"llm calls: {STATS['llm_calls']}[/dim]")
        return True

    return False


# ---------------------------------------------------------------------------
# Startup
# ---------------------------------------------------------------------------
def check_providers() -> None:
    """Check the selected model at startup. No model is a normal state: Arwen
    still starts, says so once, and refuses turns until /model picks one."""
    global MODEL, MODEL_STATE
    provider, mid = MODEL
    _invalidate_model_check()
    if provider == "ollama":
        try:
            r = requests.get(f"{_cfg['ollama_url']}/api/tags", timeout=5)
            r.raise_for_status()
            models = [m["name"] for m in r.json().get("models", [])]
        except Exception:
            console.print("[red]Ollama is not reachable[/red] (start it: ollama serve, "
                          "or set ARWEN_OLLAMA_URL).")
            console.print("[dim]Arwen keeps running without a model: she won't answer "
                          "until one is available and picked with /model <name>.[/dim]")
            MODEL_STATE = "missing"
            return
        if not models:
            console.print("[red]No Ollama models are installed.[/red]")
            console.print("[dim]Pull one (ollama pull <model>), then /model <name>. "
                          "Void itself works without a model.[/dim]")
            MODEL_STATE = "missing"
            return
        if llm.model_available(MODEL):
            MODEL_STATE = "ok"
            return
        console.print(f"[red]Model '{mid}' is not installed.[/red]")
        console.print(f"[dim]Available: {', '.join(models)}[/dim]")
        if DEFAULT_MODEL[1] in models:
            MODEL = DEFAULT_MODEL
            _invalidate_model_check()
            MODEL_STATE = "ok"
            console.print(f"[green]Starting on the default {DEFAULT_MODEL[1]} instead.[/green]")
        else:
            MODEL_STATE = "missing"
            console.print("[dim]Pick one with /model <name> (in Void: :arwen model <name>).[/dim]")
        return
    if not _cfg["router_key"]:
        console.print("[yellow]9router model selected but no API key is set — "
                      "falling back to the local default.[/yellow]")
        MODEL = DEFAULT_MODEL
        _invalidate_model_check()
        MODEL_STATE = "ok" if _model_ok() else "missing"
        return
    try:
        r = requests.get(f"{_cfg['router_url']}/v1/models",
                         headers={"Authorization": f"Bearer {_cfg['router_key']}"},
                         timeout=10)
        r.raise_for_status()
    except Exception:
        console.print(f"[yellow]9router at {_cfg['router_url']} is not responding — "
                      f"falling back to the local default for now.[/yellow]")
        MODEL = DEFAULT_MODEL
        _invalidate_model_check()
        MODEL_STATE = "ok" if _model_ok() else "missing"
        return
    MODEL_STATE = "ok"


def _short_path(path: str) -> str:
    home = str(Path.home())
    return "~" + path[len(home):] if path.startswith(home) else path


def banner(project_context: str) -> None:
    models, note = llm.list_models()
    n_router = sum(1 for m in models if m[0] == "9router")
    router = (f"{n_router} models" if n_router
              else "unreachable" if _cfg["router_key"] else "not connected")
    mid = current_model()[1]
    local = MODEL[0] == "ollama"
    voice_state = ("off" if not VOICE.enabled
                   else f"{VOICE.cfg.get('default', 'on')}, wake on"
                   if _VCFG.get("activation") == "wake" else VOICE.cfg.get("default", "on"))
    console.print()
    console.print(ui.logo(), end="")
    console.print()
    console.print(ui.status_lines([
        ("model", (mid or "none — /model to pick one") +
                  ("  (leaves this machine)" if mid and not local else "")),
        ("in", _short_path(WORK_DIR)),
        ("9router", router),
        ("thinking", THINK),
        ("mode", MODE),
        ("voice", voice_state),
    ]), end="")
    if _safety.selfedit:
        console.print(f"   [yellow]self-edit is on: {_safety.selfedit['description']}[/yellow]")
    console.print(f"\n   [dim]/help for commands, F9 to talk, Ctrl-D to leave[/dim]")

    lines = project_context.splitlines()
    summary = [l for l in lines if not l.startswith("  ") or l.strip().startswith(("Type:", "Git:"))]
    for line in summary[:5]:
        if line.strip():
            console.print(f"   [dim]{line.strip()}[/dim]")


# ---------------------------------------------------------------------------
# Headless (bench runner)
# ---------------------------------------------------------------------------
def run_headless(task: str, root: str, result_json: str | None) -> None:
    global NONINTERACTIVE
    import time

    NONINTERACTIVE = True
    set_workdir(root)
    t0 = time.monotonic()
    final = chat(task, scan_project("."))
    result = {
        "model": config.format_model(*MODEL),
        "root": WORK_DIR,
        "final_text": final,
        "wall_s": round(time.monotonic() - t0, 1),
        **STATS,
    }
    if result_json:
        Path(result_json).write_text(json.dumps(result, indent=2))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
TURN_ACTIVE = False    # guards wake mode: no new turns while one is running


def _mic_check(seconds: float = 4.0) -> None:
    """/mic: record a few seconds through her real capture path with a live
    level meter, then say what she got. Audio stays in memory only."""
    seconds = max(1.0, min(seconds, 15.0))
    if EARS.listening:
        try:
            EARS.stop(timeout=15)
        except RuntimeError:
            pass
    console.print(f"[cyan]🎙 Mic check — talk normally for {seconds:.0f}s "
                  "(try \"Arwen, what time is it?\")[/cyan]")
    live = sys.stdout.isatty()

    def meter(rms: float, prob: float) -> None:
        if not live:
            return
        db = 20 * math.log10(max(rms, 1e-5))            # -60 dBFS .. 0 → 0..30 bars
        bars = max(0, min(30, int((db + 60) / 2)))
        bar = "█" * bars + "·" * (30 - bars)
        tag = "speech" if prob >= 0.5 else "      "
        sys.stdout.write(f"\r   {bar}  {tag}")
        sys.stdout.flush()

    if EARS.transcriber is None:
        EARS.transcriber = listen_mod.Transcriber()
    res = listen_mod.mic_check(seconds, source_factory=EARS._source_factory,
                               transcriber=EARS.transcriber, on_level=meter)
    if live:
        sys.stdout.write("\r\033[K")
    good = res["verdict"] == "heard speech"
    console.print(f"   [dim]device[/dim]   {res['device']}")
    console.print(f"   [dim]levels[/dim]   floor {res['floor']:.4f}   loudest {res['peak']:.4f}"
                  f"   speech prob {res['vad_max']:.2f} [dim](needs 0.50)[/dim]")
    if res["text"]:
        console.print(f"   [dim]heard[/dim]    {res['text']}")
    console.print(f"   {'[green]' if good else '[yellow]'}{res['verdict']}[/]")
    if not good:
        console.print("   [dim]Check: headset mute off · `arecord -l` shows the mic · "
                      "voice.json input_device (now "
                      f"{_IN_DEV or 'system default'})[/dim]")
    _resume_wake()


def _wake_configured() -> bool:
    return voice_mod.load_config().get("activation") == "wake"   # /listen may have changed it


def _resume_wake() -> None:
    """Back to 'Arwen' listening after a push-to-talk, if that's the setup."""
    if _wake_configured() and not EARS.listening:
        EARS.mode = "wake"
        if not EARS.start():
            console.print(f"[yellow]Wake mode unavailable:[/yellow] {EARS._error or 'no mic'}")


def _ptt_toggle() -> str:
    """F9 (REPL or Void): first press records, second press stops and returns
    what you said. Always push-to-talk — in wake mode the 'Arwen' listener is
    paused for the recording and resumed after (F9 used to just switch the
    wake listener off, which left her deaf and captured nothing)."""
    if EARS.listening and EARS.mode == "ptt":
        try:
            text = EARS.stop(timeout=180) or ""
        except RuntimeError as e:
            console.print(f"[red]{e}[/red]")
            text = ""
        else:
            if text:
                console.print(f"[cyan]🎙 You said:[/cyan] {text}")
            else:
                console.print("[dim]🎙 Nothing captured — /mic checks what she hears.[/dim]")
        _resume_wake()
        return text
    if EARS.listening:                       # wake listener owns the mic: pause it
        try:
            EARS.stop(timeout=15)
        except RuntimeError:
            pass
    EARS.mode = "ptt"
    EARS.one_shot = False
    if EARS.start():
        console.print("[cyan]🎙 Recording — F9 again to stop[/cyan]")
    else:
        console.print(f"[red]Mic unavailable:[/red] {EARS._error or 'no device'}")
        _resume_wake()
    return ""


def _ear_key_bindings():
    """F9 = push-to-talk toggle: press to start capturing, press again to stop —
    the transcript is injected into the input line as if you typed it.
    Shift+Tab cycles chat → research → plan → build → auto without leaving the
    prompt; the mode badge and toolbar update in place."""
    from prompt_toolkit.key_binding import KeyBindings

    kb = KeyBindings()

    @kb.add("f9")
    def _toggle(event):
        text = _ptt_toggle()
        if text:
            buf = event.app.current_buffer
            buf.text = text
            buf.cursor_position = len(text)

    @kb.add("s-tab")
    def _cycle_mode(event):
        _set_mode(modes.next_mode(MODE), quiet=True)
        event.app.invalidate()

    return kb


def run_turn(user_input: str, project_context: str) -> str:
    """One user turn, spoken reply hook included. Shared by typed input and /listen."""
    global TURN_ACTIVE
    TURN_ACTIVE = True
    try:
        try:
            reply = chat(user_input, project_context)
        except KeyboardInterrupt:
            console.print("\n[yellow]⏹ Stopped.[/yellow]")
            reply = ""
    finally:
        TURN_ACTIVE = False
    if reply:
        VOICE.say(reply)
    return reply


def _void_voice(action: str) -> None:
    """Void's voice keys (F9 in the editor, :arwen voice / wake / mute): the
    same code paths as /voice, /listen and F9 in this REPL."""
    ctx = _PROJECT_CONTEXT[0] if _PROJECT_CONTEXT else ""
    if action == "stop":
        VOICE.stop()
    elif action in ("voice-on", "voice-off", "voice-toggle"):
        on = action == "voice-on" or (action == "voice-toggle" and not VOICE.enabled)
        handle_command("/voice on" if on else "/voice off", ctx)
    elif action in ("wake-on", "wake-off", "wake-toggle"):
        on = action == "wake-on" or (action == "wake-toggle"
                                     and not (EARS.listening and EARS.mode == "wake"))
        handle_command("/listen wake" if on else "/listen ptt", ctx)
    elif action == "ptt":
        # like F9, but the editor has the focus: what you said is sent at once
        text = _ptt_toggle()
        if not text:
            return
        if TURN_ACTIVE:
            console.print(f"[yellow]🎙 Still working on the last request; not sent:[/yellow] {text}")
        else:
            run_turn(text, ctx)

def _toolbar():
    mic = None
    if EARS.listening:
        mic = "listening for Arwen" if EARS.mode == "wake" else "recording, F9 to stop"
    elif _MIC_DOWN:
        mic = "mic busy"
    mid = current_model()[1]
    return ui.toolbar(mid or "no model", bool(mid) and MODEL[0] == "ollama", THINK, mic, MODE)


def main():
    import argparse

    ap = argparse.ArgumentParser(prog="arwen")
    ap.add_argument("dir", nargs="?", help="project directory to work in")
    ap.add_argument("--task", help="run one task headlessly and exit")
    ap.add_argument("--root", default=".", help="project root for --task")
    ap.add_argument("--result-json", help="write a JSON result here (with --task)")
    ap.add_argument("--version", action="store_true")
    args = ap.parse_args()

    if args.version:
        print(f"Arwen {VERSION} · {config.format_model(*MODEL)} · thinking {THINK}")
        return

    if args.task:
        run_headless(args.task, args.root, args.result_json)
        return

    if args.dir:
        set_workdir(args.dir)

    check_providers()

    console.print(f"[dim]Scanning {WORK_DIR}...[/dim]")
    project_context = scan_project(".")
    _PROJECT_CONTEXT.clear()
    _PROJECT_CONTEXT.append(project_context)
    banner(project_context)
    _state_hint = _task_state_hint()
    if _state_hint:
        console.print(f"[dim]{_state_hint}[/dim]")

    # Started by the Void editor: same REPL, plus the live buffers and review
    bridge = void_bridge.attach(name="arwen", version=VERSION, get_model=current_model,
                                on_voice=_void_voice, log=console.print)
    if bridge is not None:
        tools_mod.BUFFERS = bridge
        tools_mod.add_void_tools()
        console.print("[dim]In Void: your edits appear there for the user to accept or reject.[/dim]")

    # wake mode owns the mic from startup if that's the configured activation
    if _VCFG.get("activation") == "wake":
        EARS.mode = "wake"
        if EARS.start():
            console.print("[cyan]🎙 Wake mode active — say 'Arwen' to talk to her[/cyan]")
        else:
            console.print(f"[yellow]Wake mode unavailable:[/yellow] {EARS._error or 'no mic'}")

    session = PromptSession(history=FileHistory(str(CACHE_DIR / "prompt_history")),
                            key_bindings=_ear_key_bindings(),
                            style=ui.prompt_style(),
                            bottom_toolbar=_toolbar)

    # Launched by the wake daemon: the spoken command is her first turn; a bare
    # "Arwen" becomes a voice greeting plus one ungated spoken follow-up.
    _wake_env = os.environ.pop("ARWEN_WAKE_COMMAND", None)
    if _wake_env is not None:
        _wake_cmd = _wake_env.strip()
        if _wake_cmd:
            console.print(f"[cyan]🎙 Arwen (wake) →[/cyan] {_wake_cmd}")
            run_turn(_wake_cmd, project_context)
        else:
            _greet_and_listen()

    while True:
        try:
            user_input = session.prompt(lambda: ui.prompt_message(MODE)).strip()
        except (EOFError, KeyboardInterrupt):
            console.print(ui.farewell())
            break

        if not user_input:
            VOICE.stop()          # Enter alone = barge-in, silences her
            continue

        if VOICE.speaking:
            VOICE.stop()          # new input supersedes whatever she was saying

        if user_input.startswith("/"):
            if handle_command(user_input, project_context):
                continue

        try:
            run_turn(user_input, project_context)
        except KeyboardInterrupt:
            console.print("\n[yellow]⏹ Stopped.[/yellow]")


if __name__ == "__main__":
    main()
