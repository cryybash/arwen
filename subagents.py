"""Fresh-context subagents for Arwen.

A subagent is the same proven chat loop with its own conversation, a
role-scoped toolset, and no slash commands. It reports back as text and its
context never pollutes the main conversation.

Roles (tool access is read-only everywhere — the main agent stays the writer):
  explore  — file tools: read/grep/glob/list/scan + memory recall
  research — web tools + rag
  general  — both

The model decides when spawning is appropriate (broad codebase exploration,
parallelizable research, keeping context clean); the user can force one with
/subagent <task>.
"""

import json

import llm
import tools as tools_mod
from tools import TOOLS, execute_tool, build_ollama_tools, get_tools_description

ROLE_TOOLS = {
    "explore": {"read_file", "list_directory", "grep_files", "glob_files",
                "scan_project", "rag_search", "recall_memory"},
    "research": {"web_search", "web_fetch", "read_file", "rag_search"},
}
ROLE_TOOLS["general"] = ROLE_TOOLS["explore"] | ROLE_TOOLS["research"]

ROLE_PROMPTS = {
    "explore": """You are one of Arwen's exploration subagents. You have a fresh context
and a single mission; report your findings, do not attempt to make changes.

Investigate the task with the read-only file tools available to you.
Be thorough but efficient: locate the relevant files, read what matters,
and return a dense, factual report. Quote exact paths, symbols and line
numbers so the main agent can act on them without re-searching.""",
    "research": """You are one of Arwen's research subagents. You have a fresh context
and one sub-question of a larger research task.

Run several web_search queries with different phrasings, then web_fetch the
most promising sources and read them. Prefer primary documentation, official
sources and recent material. Ignore paywalled or empty pages and move on.

Return a compact report: key findings as bullets, each fact traceable to a
source URL. Note disagreements between sources and any gaps you could not
resolve. Do not pad — dense information only.""",
    "general": """You are one of Arwen's subagents. You have a fresh context and a
single mission. Use the read-only file tools and web tools to investigate,
then return a dense, factual report the main agent can act on directly.
Cite file paths for code findings and URLs for web findings.""",
}

MAX_ROUNDS = 12

# UI hook: arwen.py replaces this to print progress lines through rich.
progress = lambda text: print(text)


def run_subagent(task: str, role: str = "general", model: tuple | None = None,
                 think: str = "low", max_rounds: int = MAX_ROUNDS) -> str:
    """Run one subagent to completion. Returns its final report text."""
    role = role if role in ROLE_TOOLS else "general"
    allowed = ROLE_TOOLS[role]
    schema = build_ollama_tools(only=allowed)
    names = set(allowed)

    system = (
        f"{ROLE_PROMPTS[role]}\n\n"
        "## Tools\n"
        "Call tools through the tool-calling interface. Call several when it helps. "
        "After tools return, use their results to continue. Your final message "
        "should be the report — plain text, no preamble.\n\n"
        f"Available tools:\n{get_tools_description(only=allowed)}\n\n"
        f"## Your mission\n{task}"
    )

    conv: list[dict] = []
    last_text = ""
    for round_num in range(max_rounds + 1):
        result = llm.chat_with_fallback(conv, system, model=model, think=think,
                                        tools_schema=schema, tool_names=names)
        text = result["content"]
        calls = result["tool_calls"]
        last_text = text or last_text

        assistant: dict = {"role": "assistant", "content": text}
        if result["raw_tool_calls"]:
            assistant["tool_calls"] = [
                {"name": c["name"], "arguments": c["arguments"], "id": c.get("id") or f"call_{i}"}
                for i, c in enumerate(result["raw_tool_calls"])
            ]
        conv.append(assistant)

        if not calls or round_num >= max_rounds:
            return last_text or "(subagent produced no report)"

        for i, call in enumerate(calls):
            name, args = call["tool"], call.get("args", {}) or {}
            if name not in allowed:
                result_text = f"Error: tool '{name}' is not available to a subagent."
            else:
                progress(f"  [dim][{role}] {name} {_arg_preview(args)}[/dim]")
                result_text = execute_tool(name, args)
            conv.append({"role": "tool", "content": result_text,
                         "tool_name": name, "tool_call_id": call.get("id") or f"call_{i}"})

    return last_text or "(subagent produced no report)"


def _arg_preview(args: dict) -> str:
    for key in ("path", "query", "command", "pattern", "url"):
        if key in args:
            return str(args[key])[:60]
    return json.dumps(args)[:60] if args else ""


# --- tool binding (wired into the registry by arwen.py) ---
def tool_spawn_subagent(task: str, role: str = "general") -> str:
    """The model-facing entry point. Returns the subagent's report."""
    role = role if role in ROLE_TOOLS else "general"
    progress(f"[bold cyan]◇ subagent ({role})[/bold cyan] [dim]{task[:100]}[/dim]")
    report = run_subagent(task, role=role, think="low")
    progress("[dim]◇ subagent finished[/dim]")
    return report
