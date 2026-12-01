"""
Tool implementations for Arwen: web search, file I/O, code execution, project
tools, RAG. Skills, memory, subagents and the scratchpad bind their functions
into the registry at startup (arwen.py).
"""

import difflib
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from rich.console import Console

console = Console()

# Set by agent.py on startup based on CWD
PROJECT_DIR: str = os.getcwd()

# Fast external tools, used when available
_HAS_RG = shutil.which("rg") is not None


def _display(path: Path) -> str:
    """Paths in tool output are relative to the project root, so they can be passed straight back to a tool."""
    try:
        return str(path.relative_to(Path(PROJECT_DIR).resolve()))
    except ValueError:
        return str(path)


# Live editor buffers: void_bridge sets this while Arwen runs inside the Void
# editor (None otherwise, and then nothing below changes behaviour). File tools
# read unsaved buffer text through it, and edits become changes the user
# accepts or rejects in the editor.
BUFFERS = None


def _read_text(p: Path) -> str:
    if BUFFERS is not None:
        live = BUFFERS.live_text(p)
        if live is not None:
            return live
    return p.read_text(errors="replace")


def _exists(p: Path) -> bool:
    return p.exists() or (BUFFERS is not None and BUFFERS.live_text(p) is not None)


def _propose(p: Path, original: str, content: str, label: str) -> str | None:
    """Hand an edit to the editor for review; None = write the file as usual."""
    if BUFFERS is None:
        return None
    return BUFFERS.propose(p, original, content, label)


def _resolve(path: str) -> Path:
    """Resolve a path relative to the project directory."""
    p = Path(path).expanduser()
    if not p.is_absolute():
        p = Path(PROJECT_DIR) / p
    return p.resolve()


def _resolve_cwd(cwd: str = "") -> Path:
    """The directory a command runs in: the project root, or `cwd` (relative to it)."""
    p = Path(cwd).expanduser() if str(cwd).strip() else Path(PROJECT_DIR)
    if not p.is_absolute():
        p = Path(PROJECT_DIR) / p
    return p.resolve()


# ---------------------------------------------------------------------------
# Web Search
# ---------------------------------------------------------------------------

def web_search(query: str, max_results: int = 5) -> str:
    """Search the web via DuckDuckGo; returns numbered results, each with a title, URL and snippet."""
    try:
        from ddgs import DDGS
    except ImportError:
        from duckduckgo_search import DDGS

    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
        if not results:
            return "No results found."
        output = []
        for i, r in enumerate(results, 1):
            output.append(
                f"[{i}] {r['title']}\n    {r['href']}\n    {r['body']}"
            )
        return "\n\n".join(output)
    except Exception as e:
        return f"Search error: {e}"


def web_fetch(url: str) -> str:
    """Fetch and extract readable text from a URL."""
    import requests

    try:
        headers = {"User-Agent": "Mozilla/5.0 (research agent)"}
        r = requests.get(url, headers=headers, timeout=15)
        r.raise_for_status()
        content_type = r.headers.get("content-type", "")

        if "text/html" in content_type:
            from lxml import html as lxml_html

            tree = lxml_html.fromstring(r.content)
            for el in tree.xpath("//script | //style | //nav | //footer | //header"):
                el.getparent().remove(el)
            text = tree.text_content()
            lines = [line.strip() for line in text.splitlines() if line.strip()]
            text = "\n".join(lines)
            if len(text) > 8000:
                text = text[:8000] + "\n\n[...truncated]"
            return text
        else:
            text = r.text
            if len(text) > 8000:
                text = text[:8000] + "\n\n[...truncated]"
            return text
    except Exception as e:
        return f"Fetch error: {e}"


# ---------------------------------------------------------------------------
# File Operations
# ---------------------------------------------------------------------------

def read_file(path: str, start_line: int = 0, end_line: int = 0) -> str:
    """Read a file. Optionally read only a line range (1-indexed)."""
    p = _resolve(path)
    if not _exists(p):
        return f"Error: File not found: {p}"
    if p.exists() and not p.is_file():
        return f"Error: Not a file: {p}"
    try:
        lines = _read_text(p).splitlines()
        total = len(lines)

        if start_line > 0:
            s = max(0, start_line - 1)
            e = end_line if end_line > 0 else total
            selected = lines[s:e]
            numbered = [f"{i+s+1:>4} | {line}" for i, line in enumerate(selected)]
            header = f"File: {p} (lines {s+1}-{min(e, total)} of {total})"
            return header + "\n" + "\n".join(numbered)

        content = "\n".join(f"{i+1:>4} | {line}" for i, line in enumerate(lines))
        if len(content) > 50000:
            content = content[:50000] + f"\n\n[...truncated, file has {total} lines]"
        return f"File: {p} ({total} lines)\n{content}"
    except Exception as e:
        return f"Error reading file: {e}"


def _python_syntax_error(p: Path, new_content: str) -> str | None:
    """Return an error if this write would leave a previously valid .py file unparseable."""
    if p.suffix != ".py":
        return None
    try:
        compile(new_content, str(p), "exec")
        return None
    except SyntaxError as e:
        if p.exists():
            try:
                compile(p.read_text(errors="replace"), str(p), "exec")
            except SyntaxError:
                return None  # already broken before this edit; don't block attempts to fix it
        lines = new_content.splitlines()
        lo, hi = max(0, (e.lineno or 1) - 3), min(len(lines), (e.lineno or 1) + 2)
        context = "\n".join(f"{i + 1:>4} | {lines[i]}" for i in range(lo, hi))
        return (f"Error: change rejected, the result would not compile: {e.msg} (line {e.lineno}).\n"
                f"{context}\nThe file was NOT modified. Fix the indentation/syntax in your text and try again.")


def write_file(path: str, content: str) -> str:
    """Write content to a file, creating directories as needed."""
    p = _resolve(path)
    if err := _python_syntax_error(p, content):
        return err
    if BUFFERS is not None:
        try:
            before = _read_text(p) if _exists(p) else ""
        except Exception:
            before = ""
        if (handled := _propose(p, before, content, f"write_file {_display(p)}")) is not None:
            return handled
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
        return f"Written {len(content)} chars to {p}"
    except Exception as e:
        return f"Error writing file: {e}"


def _indent(line: str) -> str:
    return line[: len(line) - len(line.lstrip())]


def _fuzzy_span(lines: list[str], old_lines: list[str]) -> list[int]:
    """Start indexes where old_lines match ignoring leading/trailing whitespace on each line."""
    want = [l.strip() for l in old_lines]
    n = len(want)
    return [i for i in range(len(lines) - n + 1) if [l.strip() for l in lines[i:i + n]] == want]


def _nearest(lines: list[str], old_lines: list[str]) -> str:
    """The window of the file most similar to old_text, with line numbers, for the error message."""
    n = max(1, len(old_lines))
    target = "\n".join(l.strip() for l in old_lines)
    best, best_i = 0.0, 0
    for i in range(max(1, len(lines) - n + 1)):
        r = difflib.SequenceMatcher(None, target, "\n".join(l.strip() for l in lines[i:i + n])).quick_ratio()
        if r > best:
            best, best_i = r, i
    if best < 0.4:
        return ""
    lo, hi = max(0, best_i - 2), min(len(lines), best_i + n + 2)
    return "\nClosest text in the file:\n" + "\n".join(f"{j + 1:>4} | {lines[j]}" for j in range(lo, hi))


def _apply_one(content: str, old_text: str, new_text: str) -> tuple[str, str]:
    """Apply one edit. Returns (new_content, note). Raises ValueError with a helpful message."""
    if not old_text:
        raise ValueError("old_text is empty; to create a file use write_file")
    count = content.count(old_text)
    if count == 1:
        return content.replace(old_text, new_text, 1), ""
    if count > 1:
        raise ValueError(f"old_text matches {count} locations. Include more surrounding lines to target exactly one.")
    # Whitespace-tolerant: same lines ignoring indentation/trailing spaces; re-indent new_text to fit.
    lines = content.split("\n")
    old_lines = old_text.strip("\n").split("\n")
    spans = _fuzzy_span(lines, old_lines)
    if len(spans) > 1:
        raise ValueError(f"old_text matches {len(spans)} locations (ignoring whitespace). Include more surrounding lines.")
    if not spans:
        raise ValueError("old_text not found." + _nearest(lines, old_lines))
    i = spans[0]
    delta_file, delta_old = _indent(lines[i]), _indent(old_lines[0])
    new_lines = new_text.strip("\n").split("\n") if new_text.strip() else []
    fixed = []
    for l in new_lines:
        if l.startswith(delta_old):
            fixed.append(delta_file + l[len(delta_old):])
        else:
            fixed.append(delta_file + l.lstrip() if l.strip() else l)
    out = lines[:i] + fixed + lines[i + len(old_lines):]
    return "\n".join(out), f"(matched lines {i + 1}-{i + len(old_lines)} ignoring whitespace; re-indented the replacement)"


def edit_file(path: str, old_text: str = "", new_text: str = "", edits: list | None = None) -> str:
    """Replace text in a file. Exact match first, then a whitespace-tolerant match.

    Pass old_text/new_text for one edit, or edits=[{"old_text", "new_text"}, ...] for several,
    applied in order, all or nothing.
    """
    p = _resolve(path)
    if not _exists(p):
        return f"Error: File not found: {p}"
    if isinstance(edits, str):
        try:
            edits = json.loads(edits)
        except Exception:
            return "Error: edits must be a list of {old_text, new_text} objects."
    todo = list(edits or [])
    if old_text or not todo:
        todo.insert(0, {"old_text": old_text, "new_text": new_text})
    try:
        original = _read_text(p)
    except Exception as e:
        return f"Error reading file: {e}"
    content, notes = original, []
    for n, e in enumerate(todo, 1):
        if not isinstance(e, dict):
            return f"Error: edit {n} is not an object with old_text and new_text."
        try:
            content, note = _apply_one(content, str(e.get("old_text", "")), str(e.get("new_text", "")))
        except ValueError as err:
            prefix = f"edit {n} of {len(todo)}: " if len(todo) > 1 else ""
            return f"Error: {prefix}{err}\nThe file was NOT modified."
        if note:
            notes.append(f"edit {n}: {note}" if len(todo) > 1 else note)
    if err := _python_syntax_error(p, content):
        return err
    if (handled := _propose(p, original, content, f"edit_file {_display(p)}")) is not None:
        return handled
    try:
        p.write_text(content)
    except Exception as e:
        return f"Error writing file: {e}"
    diff = "\n".join(difflib.unified_diff(original.splitlines(), content.splitlines(), lineterm="", n=1))
    if len(diff) > 3000:
        diff = diff[:3000] + "\n[...diff truncated]"
    return f"Edited {_display(p)}" + (f" {' '.join(notes)}" if notes else "") + f"\n{diff}"


def list_directory(path: str = ".", pattern: str = "*", recursive: bool = False) -> str:
    """List directory contents, optionally with a glob pattern."""
    p = _resolve(path)
    if not p.exists():
        return f"Error: Path not found: {p}"
    if not p.is_dir():
        return f"Error: Not a directory: {p}"
    try:
        entries = sorted(p.rglob(pattern) if recursive else p.glob(pattern))
        if not entries:
            return f"No matches for pattern '{pattern}' in {p}"
        lines = []
        for e in entries[:200]:
            kind = "DIR " if e.is_dir() else "FILE"
            size = ""
            if e.is_file():
                sz = e.stat().st_size
                if sz < 1024:
                    size = f" ({sz}B)"
                elif sz < 1024 * 1024:
                    size = f" ({sz/1024:.1f}KB)"
                else:
                    size = f" ({sz/1024/1024:.1f}MB)"
            rel = e.relative_to(p) if recursive else e.name
            lines.append(f"  {kind} {rel}{size}")
        result = f"Directory: {p}\n" + "\n".join(lines)
        if len(entries) > 200:
            result += f"\n  ...and {len(entries) - 200} more"
        return result
    except Exception as e:
        return f"Error listing directory: {e}"


def grep_files(pattern: str, path: str = ".", file_glob: str = "*") -> str:
    """Search for a text pattern across files in a directory. Case-insensitive.

    Uses ripgrep when available (fast, respects .gitignore), otherwise falls
    back to a pure-Python scan.
    """
    p = _resolve(path)
    if not p.exists():
        return f"Error: Path not found: {p}"

    # Fast path: ripgrep
    if _HAS_RG:
        cmd = [
            "rg", "--line-number", "--no-heading", "--color", "never",
            "--max-count", "5", "--max-columns", "300", "-i", "-F",
        ]
        if file_glob and file_glob != "*":
            cmd += ["--glob", file_glob]
        cmd += ["--", pattern, str(p)]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            out = r.stdout.strip()
            if not out:
                return f"No matches for '{pattern}'"
            lines = out.splitlines()
            shown = lines[:80]
            # Make paths relative to the search root for readability
            rels = []
            for line in shown:
                rels.append("  " + line.replace(str(Path(PROJECT_DIR).resolve()) + os.sep, ""))
            result = f"Matches for '{pattern}':\n" + "\n".join(rels)
            if len(lines) > 80:
                result += f"\n  ...and {len(lines) - 80} more matches"
            return result
        except Exception:
            pass  # fall through to Python implementation

    # Fallback: pure Python
    try:
        matches = []
        search_paths = list(p.rglob(file_glob)) if p.is_dir() else [p]
        for fp in search_paths[:1000]:
            if not fp.is_file():
                continue
            if fp.suffix.lower() in {".pyc", ".so", ".o", ".bin", ".exe", ".png", ".jpg", ".gif", ".zip", ".tar", ".gz"}:
                continue
            try:
                lines = fp.read_text(errors="replace").splitlines()
                for i, line in enumerate(lines, 1):
                    if pattern.lower() in line.lower():
                        matches.append(f"  {_display(fp)}:{i}: {line.strip()}")
                        if len(matches) >= 80:
                            break
            except Exception:
                continue
            if len(matches) >= 80:
                break
        if not matches:
            return f"No matches for '{pattern}'"
        return f"Matches for '{pattern}':\n" + "\n".join(matches)
    except Exception as e:
        return f"Error searching: {e}"


def glob_files(pattern: str, path: str = ".") -> str:
    """Find files whose path matches a glob pattern, searched recursively.

    Examples: '*.py' finds Python files at any depth; 'src/**/*.ts' scopes to src.
    """
    p = _resolve(path)
    if not p.exists():
        return f"Error: Path not found: {p}"
    if not p.is_dir():
        return f"Error: Not a directory: {p}"
    try:
        matches = []
        for fp in p.rglob(pattern):
            # Skip junk directories
            if any(part in SKIP_DIRS for part in fp.parts):
                continue
            if fp.is_file():
                matches.append(fp)
        if not matches:
            return f"No files matching '{pattern}' in {p}"
        # Sort by most recently modified (most relevant first), like Claude Code
        matches.sort(key=lambda f: f.stat().st_mtime, reverse=True)
        lines = [f"  {_display(f)}" for f in matches[:200]]
        result = f"Files matching '{pattern}' ({len(matches)} found):\n" + "\n".join(lines)
        if len(matches) > 200:
            result += f"\n  ...and {len(matches) - 200} more"
        return result
    except Exception as e:
        return f"Error globbing: {e}"


# ---------------------------------------------------------------------------
# Plan / todo tracking (like Claude Code's TodoWrite) — keeps the model on
# track across multi-step tasks, which matters a lot for smaller local models.
# ---------------------------------------------------------------------------

PLAN: list[dict] = []
_STATUS_ICON = {"pending": "○", "in_progress": "▸", "done": "✔"}


def update_plan(steps: list) -> str:
    """Create or update the task plan. Pass the FULL list of steps every time.

    Each step is either a string or an object {"step": str, "status": one of
    "pending" | "in_progress" | "done"}.
    """
    global PLAN
    if isinstance(steps, str):
        # Tolerate a JSON string or a newline list
        try:
            steps = json.loads(steps)
        except Exception:
            steps = [s for s in steps.splitlines() if s.strip()]
    if not isinstance(steps, list):
        return "Error: 'steps' must be a list."

    new_plan = []
    for s in steps:
        if isinstance(s, str):
            new_plan.append({"step": s.strip(), "status": "pending"})
        elif isinstance(s, dict):
            text = str(s.get("step") or s.get("task") or s.get("name") or "").strip()
            status = str(s.get("status", "pending")).strip().lower()
            if status not in _STATUS_ICON:
                status = "pending"
            if text:
                new_plan.append({"step": text, "status": status})
    if not new_plan:
        return "Error: no valid steps provided."
    PLAN = new_plan
    return render_plan()


def render_plan() -> str:
    if not PLAN:
        return "No active plan."
    lines = ["Plan:"]
    for item in PLAN:
        lines.append(f"  {_STATUS_ICON.get(item['status'], '[ ]')} {item['step']}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Code Execution
# ---------------------------------------------------------------------------

def run_python(code: str, cwd: str = "") -> str:
    """Execute Python code in a subprocess and return output."""
    work = _resolve_cwd(cwd)
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False, dir=str(work)) as f:
        f.write(code)
        f.flush()
        try:
            result = subprocess.run(
                [sys.executable, f.name],
                capture_output=True,
                text=True,
                timeout=60,
                cwd=str(work),
            )
            output = result.stdout
            if result.returncode != 0:
                output += f"\n[stderr]\n{result.stderr}"
            return output or "[No output]"
        except subprocess.TimeoutExpired:
            return "[Execution timed out after 60s]"
        finally:
            os.unlink(f.name)


def run_shell(command: str, cwd: str = "") -> str:
    """Execute a shell command in the project directory (or `cwd`) and return output."""
    try:
        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=60,
            cwd=str(_resolve_cwd(cwd)),
        )
        output = result.stdout
        if result.returncode != 0:
            output += f"\n[stderr]\n{result.stderr}"
        if len(output) > 15000:
            output = output[:15000] + "\n[...truncated]"
        return output or "[No output]"
    except subprocess.TimeoutExpired:
        return "[Command timed out after 60s]"
    except Exception as e:
        return f"Error: {e}"


def run_file(path: str, cwd: str = "", args: str = "") -> str:
    """Run a file and return its output. .py runs on Python, .sh on /bin/sh,
    anything else must be executable. `cwd` picks where it runs."""
    p = _resolve(path)
    if not p.exists() or not p.is_file():
        return f"Error: File not found: {p}"
    if BUFFERS is not None and BUFFERS.buffer_modified(p):
        return (f"Error: {p.name} has unsaved changes in Void. Save it first with save_file "
                "(the buffer is what you and the user see), then run it.")
    work = _resolve_cwd(cwd)
    extra = shlex.split(args) if args.strip() else []
    if p.suffix == ".py":
        cmd = [sys.executable, str(p), *extra]
    elif p.suffix in (".sh", ".bash"):
        cmd = ["/bin/sh", str(p), *extra]
    else:
        cmd = [str(p), *extra]
    if not os.access(cmd[0], os.X_OK):
        return (f"Error: {p.name} is not executable. For compiled code (e.g. C++) use run_shell "
                "to build and run it.")
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60, cwd=str(work))
        out = result.stdout
        if result.returncode != 0:
            out += f"\n[stderr]\n{result.stderr}"
        return out or "[No output]"
    except subprocess.TimeoutExpired:
        return "[Execution timed out after 60s]"
    except Exception as e:
        return f"Error: {e}"


# ---------------------------------------------------------------------------
# Project scanning
# ---------------------------------------------------------------------------

SKIP_DIRS = {
    ".git", ".hg", ".svn", "node_modules", "__pycache__", ".venv", "venv",
    "env", ".env", "dist", "build", ".next", ".cache", "target",
    ".idea", ".vscode", "vendor", ".tox", ".mypy_cache", ".pytest_cache",
    "chromadb", ".eggs", "*.egg-info",
}

PROJECT_MARKERS = {
    "package.json": "Node.js/JavaScript",
    "Cargo.toml": "Rust",
    "go.mod": "Go",
    "pyproject.toml": "Python",
    "setup.py": "Python",
    "requirements.txt": "Python",
    "Makefile": "Make",
    "CMakeLists.txt": "C/C++ (CMake)",
    "pom.xml": "Java (Maven)",
    "build.gradle": "Java/Kotlin (Gradle)",
    "Gemfile": "Ruby",
    "composer.json": "PHP",
    ".sln": "C#/.NET",
    "platformio.ini": "PlatformIO/Embedded",
    "arduino.json": "Arduino",
}


def scan_project(path: str = ".") -> str:
    """Scan the project directory and return a structured summary."""
    p = _resolve(path)
    if not p.is_dir():
        return f"Not a directory: {p}"

    info = {"path": str(p), "markers": [], "structure": [], "git": None}

    # Detect project type
    for marker, lang in PROJECT_MARKERS.items():
        if (p / marker).exists():
            info["markers"].append(f"{lang} ({marker})")

    # Git info
    try:
        branch = subprocess.run(
            ["git", "branch", "--show-current"],
            capture_output=True, text=True, cwd=str(p), timeout=5
        )
        if branch.returncode == 0 and branch.stdout.strip():
            info["git"] = {"branch": branch.stdout.strip()}
            status = subprocess.run(
                ["git", "status", "--porcelain"],
                capture_output=True, text=True, cwd=str(p), timeout=5
            )
            if status.returncode == 0:
                changes = status.stdout.strip().splitlines()
                info["git"]["uncommitted_changes"] = len(changes)
            log = subprocess.run(
                ["git", "log", "--oneline", "-5"],
                capture_output=True, text=True, cwd=str(p), timeout=5
            )
            if log.returncode == 0:
                info["git"]["recent_commits"] = log.stdout.strip().splitlines()
    except Exception:
        pass

    # Directory tree (top 2 levels, skip junk)
    def _tree(dir_path: Path, prefix: str = "", depth: int = 0) -> list[str]:
        if depth > 2:
            return []
        lines = []
        try:
            entries = sorted(dir_path.iterdir(), key=lambda e: (not e.is_dir(), e.name.lower()))
        except PermissionError:
            return []
        dirs = [e for e in entries if e.is_dir() and e.name not in SKIP_DIRS and not e.name.startswith(".")]
        files = [e for e in entries if e.is_file() and not e.name.startswith(".")]

        for d in dirs[:20]:
            lines.append(f"{prefix}{d.name}/")
            lines.extend(_tree(d, prefix + "  ", depth + 1))
        for f in files[:30]:
            lines.append(f"{prefix}{f.name}")
        remaining = max(0, len(dirs) - 20) + max(0, len(files) - 30)
        if remaining:
            lines.append(f"{prefix}...{remaining} more")
        return lines

    info["structure"] = _tree(p)

    # Format output
    out = [f"Project: {p}"]
    if info["markers"]:
        out.append(f"Type: {', '.join(info['markers'])}")
    if info["git"]:
        g = info["git"]
        out.append(f"Git: branch={g['branch']}, {g.get('uncommitted_changes', 0)} uncommitted changes")
        if g.get("recent_commits"):
            out.append("Recent commits:")
            for c in g["recent_commits"]:
                out.append(f"  {c}")
    out.append("\nStructure:")
    out.extend(f"  {line}" for line in info["structure"][:80])

    return "\n".join(out)


# ---------------------------------------------------------------------------
# Void editor control (only while Arwen runs inside the Void editor)
# ---------------------------------------------------------------------------

_NO_VOID = "Error: not running inside the Void editor, so there is no editor to control."


def open_file(path: str = "", new_tab: bool = False) -> str:
    """Open a file in Void (a new tab, or switch to its tab); empty path = new empty tab."""
    if BUFFERS is None:
        return _NO_VOID
    return BUFFERS.open_file(path, bool(new_tab))


def new_tab(path: str = "") -> str:
    """Open a new tab in Void, optionally for `path`."""
    if BUFFERS is None:
        return _NO_VOID
    return BUFFERS.open_file(path, True)


def switch_tab(target: str = "next") -> str:
    """Switch tabs: next, prev, a 1-based tab number, a path or a file name."""
    if BUFFERS is None:
        return _NO_VOID
    t = str(target).strip()
    if t in ("next", "prev"):
        return BUFFERS.tab_action(t)
    doc = BUFFERS._doc_id_for(t)
    if doc is None:
        return f"Error: no open tab matches {t!r}. The tabs are listed in your context."
    return BUFFERS.tab_action("select", doc=doc)


def close_tab(force: bool = False) -> str:
    """Close Void's active tab (force closes it even with unsaved changes)."""
    if BUFFERS is None:
        return _NO_VOID
    return BUFFERS.tab_action("close", force=bool(force))


def save_file(path: str = "", tab: str = "", force: bool = False) -> str:
    """Save a tab in Void. With `path` it is Save As and the tab uses that path."""
    if BUFFERS is None:
        return _NO_VOID
    return BUFFERS.save_file(path, tab, bool(force))


def open_terminal(action: str = "toggle") -> str:
    """Void's terminal pane: show, hide, toggle or stop."""
    if BUFFERS is None:
        return _NO_VOID
    return BUFFERS.terminal(str(action or "toggle"))


def run_editor_command(command: str) -> str:
    """Run an ex command in Void (e.g. 'tabnew notes.md', 'tabn', 'w')."""
    if BUFFERS is None:
        return _NO_VOID
    return BUFFERS.editor_command(command)


# ---------------------------------------------------------------------------
# Tool registry
# ---------------------------------------------------------------------------

TOOLS = {
    "web_search": {
        "function": web_search,
        "description": "Search the web for information. Use for current events, documentation, tutorials, or any factual lookup.",
        "parameters": {
            "query": "The search query string",
            "max_results": "(optional) Number of results, default 5",
        },
    },
    "web_fetch": {
        "function": web_fetch,
        "description": "Fetch and read the content of a web page URL. Use to get full text from a search result or any URL.",
        "parameters": {
            "url": "The URL to fetch",
        },
    },
    "read_file": {
        "function": read_file,
        "description": "Read a file's contents with line numbers. Supports reading a specific line range.",
        "parameters": {
            "path": "Path to the file (relative to project root or absolute)",
            "start_line": "(optional) Start line number (1-indexed)",
            "end_line": "(optional) End line number",
        },
    },
    "write_file": {
        "function": write_file,
        "description": "Create or overwrite a file. Creates directories as needed.",
        "parameters": {
            "path": "Path where the file should be written",
            "content": "The full content to write",
        },
    },
    "edit_file": {
        "function": edit_file,
        "description": "Make a surgical edit to a file — replace a specific block of text with new text. Much better than write_file for modifying existing files because it only changes what you target.",
        "parameters": {
            "path": "Path to the file",
            "old_text": "(optional) The text to replace. Exact match first; differences in indentation are tolerated. Include enough lines to be unique.",
            "new_text": "(optional) The replacement text",
            "edits": "(optional) Several edits at once: list of {\"old_text\", \"new_text\"}, applied in order, all or nothing",
        },
    },
    "list_directory": {
        "function": list_directory,
        "description": "List files and folders in a directory, optionally filtered by glob pattern.",
        "parameters": {
            "path": "(optional) Directory path, default is project root",
            "pattern": "(optional) Glob pattern like '*.py' or '**/*.js'",
            "recursive": "(optional) true to search recursively",
        },
    },
    "grep_files": {
        "function": grep_files,
        "description": "Search for a text pattern across files in a directory. Case-insensitive.",
        "parameters": {
            "pattern": "Text pattern to search for",
            "path": "(optional) Directory to search in",
            "file_glob": "(optional) File pattern like '*.py'",
        },
    },
    "glob_files": {
        "function": glob_files,
        "description": "Find files by glob pattern, searched recursively, newest first. Use to locate files by name/extension (e.g. '*.py', 'src/**/*.ts') before reading them.",
        "parameters": {
            "pattern": "Glob pattern like '*.py' or 'src/**/*.ts'",
            "path": "(optional) Directory to search in, default is project root",
        },
    },
    "update_plan": {
        "function": update_plan,
        "description": "Create or update a step-by-step task plan for multi-step work. Pass the FULL list of steps every time, marking each 'pending', 'in_progress', or 'done'. Use this to stay organized on anything that takes more than one or two tool calls.",
        "parameters": {
            "steps": "List of steps. Each is {\"step\": \"...\", \"status\": \"pending|in_progress|done\"}.",
        },
    },
    "run_python": {
        "function": run_python,
        "description": "Execute Python code and return the output. Runs in the project directory, or in `cwd`.",
        "parameters": {
            "code": "Python code to execute",
            "cwd": "(optional) Directory to run it in (relative to the project root or absolute)",
        },
    },
    "run_shell": {
        "function": run_shell,
        "description": "Execute a shell command in the project directory (or `cwd`) and return output. Use for git, builds, tests, package management, etc.",
        "parameters": {
            "command": "Shell command to run",
            "cwd": "(optional) Directory to run it in (relative to the project root or absolute)",
        },
    },
    "run_file": {
        "function": run_file,
        "description": "Run a file and return its output: .py on Python, .sh on /bin/sh, anything else must be executable. Use `cwd` and `args` to run it from a specific place.",
        "parameters": {
            "path": "Path to the file to run",
            "cwd": "(optional) Directory to run it in (relative to the project root or absolute)",
            "args": "(optional) Command-line arguments",
        },
    },
    "scan_project": {
        "function": scan_project,
        "description": "Scan the project directory to understand its structure, type, and git status. Use at the start of working on a project.",
        "parameters": {
            "path": "(optional) Directory to scan, default is project root",
        },
    },
    "rag_index": {
        "function": None,  # Bound at runtime from rag.py
        "description": "Index a directory of documents for semantic search. Supports code files, markdown, text.",
        "parameters": {
            "path": "Directory path to index",
            "file_types": "(optional) Comma-separated extensions like 'py,md,txt'",
        },
    },
    "rag_search": {
        "function": None,  # Bound at runtime from rag.py
        "description": "Semantically search your indexed documents. Returns the most relevant chunks.",
        "parameters": {
            "query": "Natural language search query",
            "n_results": "(optional) Number of results, default 5",
        },
    },
    "load_skill": {
        "function": None,  # Bound at runtime from skills.py
        "description": "Load the full instructions of a skill by name. Call this as soon as a task "
                       "matches a skill's description in the skills list — the instructions arrive as "
                       "the tool result and you then follow them for the task.",
        "parameters": {
            "name": "Skill name, e.g. 'commit', 'debug', 'review', 'research'",
        },
    },
    "remember": {
        "function": None,  # Bound at runtime from memory.py
        "description": "Save a durable fact to memory so it persists across sessions. Use for user "
                       "preferences, project decisions, and anything you'd want to know next time.",
        "parameters": {
            "fact": "The fact to remember, one concise sentence",
            "scope": "(optional) 'user' (default, persists everywhere) or 'project' (ARWEN.md in this project)",
        },
    },
    "recall_memory": {
        "function": None,  # Bound at runtime from memory.py
        "description": "Search your project and user memory for something previously remembered.",
        "parameters": {
            "query": "What to look for",
        },
    },
    "spawn_subagent": {
        "function": None,  # Bound at runtime from subagents.py
        "description": "Launch a fresh-context subagent that investigates a self-contained task with "
                       "read-only file and web tools and reports back. Use it for: broad codebase "
                       "exploration, research you want parallel and isolated from this conversation, or "
                       "any subtask that would otherwise flood this context with detail. The report "
                       "arrives as the tool result.",
        "parameters": {
            "task": "A complete, self-contained mission: goal, where to look, and what to report back",
            "role": "(optional) 'general' (default), 'explore' (files/codebase), or 'research' (web)",
        },
    },
    "scratchpad": {
        "function": None,  # Bound at runtime (session state in arwen.py)
        "description": "Append a short note to your persistent task scratchpad — decisions made, "
                       "findings, key file locations, errors understood, next-step reasoning. Notes "
                       "survive context trimming and are shown back to you every turn, so you can "
                       "reason deeply across a long task instead of holding it all in your head. "
                       "Use it on complex work after every substantive step.",
        "parameters": {
            "text": "The note to record — one dense line",
            "action": "(optional) 'add' (default) or 'clear' to wipe the scratchpad for a fresh task",
        },
    },
}


def add_void_tools() -> None:
    """Add the editor-control tools while Arwen runs inside Void (idempotent).

    Standalone Arwen never gets them: only `attach()` in Void calls this.
    """
    if "open_file" in TOOLS:
        return
    TOOLS.update({
        "open_file": {
            "function": open_file,
            "description": "Open a file in the Void editor: a new tab, or switch to its tab when it "
                           "is already open. Use this when the user asks you to open or show a file "
                           "in the editor, or to write a file into a new tab (open it, then use "
                           "write_file/edit_file — your changes still arrive for accept/reject).",
            "parameters": {
                "path": "Path to open (relative to the project root or absolute)",
                "new_tab": "(optional) true to always open a new tab",
            },
        },
        "new_tab": {
            "function": new_tab,
            "description": "Open a new tab in Void, optionally for a file path. An empty path gives "
                           "an untitled buffer; save it later with save_file.",
            "parameters": {
                "path": "(optional) File path for the new tab; empty for an untitled buffer",
            },
        },
        "switch_tab": {
            "function": switch_tab,
            "description": "Switch the active tab in Void. Use 'next' or 'prev', a 1-based tab "
                           "number, a file path, or a file name. The open tabs are listed in your "
                           "context and in the editor state.",
            "parameters": {
                "target": "next, prev, a tab number (1-based), a file path or a file name",
            },
        },
        "close_tab": {
            "function": close_tab,
            "description": "Close the active tab in Void. It refuses when the buffer has unsaved "
                           "changes unless force is true.",
            "parameters": {
                "force": "(optional) true to close even with unsaved changes",
            },
        },
        "save_file": {
            "function": save_file,
            "description": "Save a tab's buffer in Void. With `path` it is Save As: the file is "
                           "written there and the tab takes that path. Without `path` it saves the "
                           "tab's own file. Use `tab` to pick a specific open tab.",
            "parameters": {
                "path": "(optional) Save As this path (the tab then uses it); empty saves in place",
                "tab": "(optional) Which tab: its path, file name or 1-based number; empty = active",
                "force": "(optional) true to save even if the file changed on disk",
            },
        },
        "open_terminal": {
            "function": open_terminal,
            "description": "Show, hide, toggle or stop Void's terminal pane (a real shell the user "
                           "can see and type in).",
            "parameters": {
                "action": "(optional) show, hide, toggle (default) or stop",
            },
        },
        "run_editor_command": {
            "function": run_editor_command,
            "description": "Run an ex command in Void (the user sees it happen), for editor things "
                           "the other tools don't cover: 'tabnew notes.md', 'tabn', 'tabp', 'w', "
                           "'%s/a/b/g'. It waits while the user is typing; Void never quits for you.",
            "parameters": {
                "command": "The ex command, without the leading colon",
            },
        },
    })


def get_tools_description(only: set[str] | None = None) -> str:
    """Generate the tool descriptions for the system prompt (prompt-based mode).

    `only` restricts the list, e.g. for subagents with a scoped toolset.
    """
    lines = []
    for name, info in TOOLS.items():
        if only is not None and name not in only:
            continue
        params = ", ".join(
            f"{k}: {v}" for k, v in info["parameters"].items()
        )
        lines.append(f"- **{name}**({params}): {info['description']}")
    return "\n".join(lines)


# Parameters that should be typed as integers / booleans / arrays in the
# native tool schema (everything else defaults to string).
_INT_PARAMS = {"max_results", "n_results", "start_line", "end_line"}
_BOOL_PARAMS = {"recursive", "new_tab", "force"}
_ARRAY_PARAMS = {"steps", "edits"}


def build_ollama_tools(only: set[str] | None = None) -> list:
    """Build an Ollama/OpenAI-style JSON tool schema from the registry.

    Used in native tool-calling mode for models that support it. `only`
    restricts the schema, e.g. for subagents with a scoped toolset.
    """
    schema = []
    for name, info in TOOLS.items():
        if only is not None and name not in only:
            continue
        props = {}
        required = []
        for pname, pdesc in info["parameters"].items():
            optional = pdesc.strip().lower().startswith("(optional)")
            if pname in _INT_PARAMS:
                ptype = "integer"
            elif pname in _BOOL_PARAMS:
                ptype = "boolean"
            elif pname in _ARRAY_PARAMS:
                ptype = "array"
            else:
                ptype = "string"
            prop = {"type": ptype, "description": pdesc}
            if ptype == "array":
                prop["items"] = {"type": "object"}
            props[pname] = prop
            if not optional:
                required.append(pname)
        schema.append({
            "type": "function",
            "function": {
                "name": name,
                "description": info["description"],
                "parameters": {
                    "type": "object",
                    "properties": props,
                    "required": required,
                },
            },
        })
    return schema


def execute_tool(name: str, args: dict) -> str:
    """Execute a tool by name with the given arguments."""
    if name not in TOOLS:
        return f"Unknown tool: {name}"
    func = TOOLS[name]["function"]
    if func is None:
        return f"Tool '{name}' is not initialized. Index some documents first."
    try:
        return func(**args)
    except TypeError as e:
        return f"Tool argument error: {e}"
    except Exception as e:
        return f"Tool error: {e}"
