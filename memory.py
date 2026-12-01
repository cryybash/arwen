"""Arwen's memory: two layers, both plain markdown, both local.

  * Project memory — ARWEN.md in the working root. Read at startup and
    injected into the system prompt (token-capped).
  * User memory — ~/.config/arwen/memory.md. Facts about the user and their
    preferences that persist across every project.

The remember/recall_memory tools extend and search both layers. Secrets are
redacted before anything is written (safety.redact). Owner-only permissions.
"""

import difflib
import os
import re
from datetime import datetime
from pathlib import Path

import config
from safety import redact

PROJECT_MEMORY_NAME = "ARWEN.md"


def user_memory_path() -> Path:
    return config.config_dir() / "memory.md"


def project_memory_path(workdir: str) -> Path:
    return Path(workdir) / PROJECT_MEMORY_NAME


def _cap(text: str, limit: int) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    return text[:limit] + "\n[...truncated]"


def startup_context(workdir: str, cap: int = 3500) -> dict:
    """Both memory layers for the system prompt: {"project": str, "user": str}."""
    out = {"project": "", "user": ""}
    p = project_memory_path(workdir)
    if p.exists():
        try:
            out["project"] = _cap(p.read_text(errors="replace"), cap)
        except OSError:
            pass
    user_mem = user_memory_path()
    if user_mem.exists():
        try:
            out["user"] = _cap(user_mem.read_text(errors="replace"), cap)
        except OSError:
            pass
    return out


def remember(fact: str, scope: str = "user", workdir: str = ".") -> str:
    """Append a durable fact. Secrets are redacted before storage."""
    fact = redact(str(fact).strip())
    if not fact:
        return "Error: nothing to remember (empty fact)."
    stamp = datetime.now().strftime("%Y-%m-%d")
    line = f"- [{stamp}] {fact}"

    if scope == "project":
        path = project_memory_path(workdir)
        section = "## Agent notes"
    else:
        cdir = config.config_dir()
        cdir.mkdir(parents=True, exist_ok=True)
        os.chmod(cdir, 0o700)
        path = user_memory_path()
        section = "## Facts"

    try:
        text = path.read_text(errors="replace") if path.exists() else ""
        if section not in text:
            text = text.rstrip() + f"\n\n{section}\n"
        path.write_text(text.rstrip() + "\n" + line + "\n")
        os.chmod(path, 0o600)
        return f"Remembered ({scope}): {fact}"
    except OSError as e:
        return f"Error writing memory: {e}"


def _search_text(query: str, text: str, path: str) -> list[str]:
    """Line-window matches: case-insensitive substring, then fuzzy fallback."""
    if not text:
        return []
    lines = text.splitlines()
    q = query.lower()
    hits = [i for i, l in enumerate(lines) if q in l.lower()]
    if not hits:
        # fuzzy: best single line
        best, best_r = None, 0.0
        for i, l in enumerate(lines):
            r = difflib.SequenceMatcher(None, q, l.lower()).quick_ratio()
            if r > best_r:
                best, best_r = i, r
        if best is not None and best_r > 0.55:
            hits = [best]
    out = []
    for i in hits[:8]:
        lo, hi = max(0, i - 1), min(len(lines), i + 2)
        window = "\n".join(f"  {lines[j]}" for j in range(lo, hi))
        out.append(f"[{path}]\n{window}")
    return out


def recall(query: str, workdir: str = ".") -> str:
    """Search both memory layers for a query."""
    results: list[str] = []
    p = project_memory_path(workdir)
    if p.exists():
        try:
            results += _search_text(query, p.read_text(errors="replace"), str(p))
        except OSError:
            pass
    user_mem = user_memory_path()
    if user_mem.exists():
        try:
            results += _search_text(query, user_mem.read_text(errors="replace"), str(user_mem))
        except OSError:
            pass
    if not results:
        return (f"No memory matches for '{query}'. "
                "If it should be remembered, tell me or use the remember tool.")
    return "\n\n".join(results[:12])


def show_user_memory() -> str:
    user_mem = user_memory_path()
    if user_mem.exists():
        text = user_mem.read_text(errors="replace").strip()
        return text or "(empty)"
    return "(no user memory yet — remember something with /remember <fact>)"


# --- tool bindings (wired into the registry by arwen.py) ---
def tool_remember(fact: str, scope: str = "user") -> str:
    return remember(fact, scope, os.getcwd())


def tool_recall(query: str) -> str:
    return recall(query, os.getcwd())
