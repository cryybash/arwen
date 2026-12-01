"""Arwen's skill system.

A skill is a markdown file whose body is a protocol Arwen follows when a task
matches its description. Minimal frontmatter:

    ---
    name: commit
    description: Create a clean, conventional git commit for staged work.
    ---

Skills load from (later shadows earlier):
  <repo>/skills/            built-in
  ~/.config/arwen/skills/   user skills — also where imports land
  <project>/.arwen/skills/  per-project

They are advertised in the system prompt as one-liners; Arwen pulls the full
instructions through the load_skill tool when a task matches, or the user
forces one with /skill <name>. /skill import copies a skill in from a local
path or fetches a .md from a URL.
"""

import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import requests

import config
from safety import redact

REPO = Path(__file__).resolve().parent
BUILTIN_DIR = REPO / "skills"


def user_dir() -> Path:
    return config.config_dir() / "skills"

_FRONT_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n?", re.DOTALL)
_KV_RE = re.compile(r"^(\w[\w -]*)\s*:\s*(.+?)\s*$", re.MULTILINE)


@dataclass
class Skill:
    name: str
    description: str
    path: Path
    source: str                 # builtin | user | project
    instructions: str = field(default="")
    removable: bool = False


def _parse(path: Path, source: str) -> Skill | None:
    try:
        text = path.read_text(errors="replace")
    except OSError:
        return None
    name, desc = None, None
    m = _FRONT_RE.match(text)
    if m:
        kv = dict(_KV_RE.findall(m.group(1)))
        name = kv.get("name")
        desc = kv.get("description")
        body = text[m.end():]
    else:
        body = text
    if not name:
        name = path.stem.lower().replace(" ", "-")
    if not desc:
        first = next((l.strip() for l in body.splitlines() if l.strip()), "")
        desc = first[:140] or "(no description)"
    return Skill(name=name.lower().strip(), description=desc.strip(), path=path,
                 source=source, instructions=body.strip(),
                 removable=source in ("user", "project"))


def _skill_files(root: Path) -> list[Path]:
    """<root>/<name>.md and <root>/<name>/SKILL.md (or <root>/<name>/<name>.md)."""
    if not root.is_dir():
        return []
    out = []
    for p in sorted(root.glob("*.md")):
        out.append(p)
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        for cand in (d / "SKILL.md", d / f"{d.name}.md"):
            if cand.exists():
                out.append(cand)
                break
    return out


def load_all(workdir: str = ".") -> dict[str, Skill]:
    """All discoverable skills, shadowing: project > user > builtin."""
    skills: dict[str, Skill] = {}
    for root, source in ((BUILTIN_DIR, "builtin"),
                         (user_dir(), "user"),
                         (Path(workdir) / ".arwen" / "skills", "project")):
        for f in _skill_files(root):
            s = _parse(f, source)
            if s:
                skills[s.name] = s
    return skills


def list_lines(workdir: str = ".") -> list[str]:
    skills = load_all(workdir)
    if not skills:
        return ["(no skills installed)"]
    out = []
    for name in sorted(skills):
        s = skills[name]
        out.append(f"  {name} [{s.source}] — {s.description}")
    return out


def instructions(name: str, workdir: str = ".") -> str:
    s = load_all(workdir).get(name.lower().strip())
    if not s:
        available = ", ".join(sorted(load_all(workdir)))
        return f"Error: no skill named '{name}'. Available: {available or '(none)'}"
    return (f"# Skill: {s.name}\n{s.instructions}\n"
            f"(Follow this protocol for the current task. Source: {s.path})")


# --- import / remove -------------------------------------------------------
def import_skill(src: str) -> str:
    """Copy a skill from a local file/directory or a URL into the user dir."""
    dest_root = user_dir()
    dest_root.mkdir(parents=True, exist_ok=True)
    src = src.strip()
    p = Path(src).expanduser()
    if re.match(r"^https?://", src):
        try:
            r = requests.get(src, timeout=20, headers={"User-Agent": "arwen-skill-import"})
            r.raise_for_status()
        except Exception as e:
            return f"Error fetching {src}: {e}"
        name = p.name or "imported_skill"
        if not name.endswith(".md"):
            name += ".md"
        name = re.sub(r"[^\w.-]", "_", name)
        dest = dest_root / name
        dest.write_text(redact(r.text))
        return f"Imported skill to {dest} — it loads on next startup (or /skill list)."
    if not p.exists():
        return f"Error: not found: {p}"
    if p.is_file():
        dest = dest_root / p.name
        shutil.copy2(p, dest)
        return f"Imported skill to {dest}."
    if p.is_dir():
        # one skill folder: copy whole folder
        dest = dest_root / p.name
        if dest.exists():
            return f"Error: {dest} already exists."
        shutil.copytree(p, dest)
        return f"Imported skill folder to {dest}."
    return f"Error: {p} is neither a file nor a directory."


def remove_skill(name: str, workdir: str = ".") -> str:
    s = load_all(workdir).get(name.lower().strip())
    if not s:
        return f"Error: no skill named '{name}'."
    if not s.removable:
        return f"Error: '{name}' is a built-in skill; it can't be removed from here."
    try:
        if s.path.is_file():
            s.path.unlink()
            parent = s.path.parent
            if parent != user_dir() and not any(parent.iterdir()):
                parent.rmdir()
        else:
            shutil.rmtree(s.path)
    except OSError as e:
        return f"Error removing skill: {e}"
    return f"Removed skill '{name}'."


# --- tool bindings (wired into the registry by arwen.py) ---
def tool_load_skill(name: str) -> str:
    return instructions(name)
