"""Arwen's safety layer.

One agent, so the policy is simple and lives in code, not prompts:

  * destructive shell/Python commands pause for confirmation,
  * reads/writes of sensitive locations (.ssh, .env, keys, ...) pause,
  * writes outside the granted roots pause,
  * writes to Arwen's own source pause — she never silently edits herself,
  * plan mode is read-only: write/exec tools are blocked outright,
  * auto mode auto-approves confirmations, except a hard floor of catastrophic
    system commands and sensitive files (still confirmed),
  * secrets found in text are redacted before they can be stored or shown.
"""

import re
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Toolsets
# ---------------------------------------------------------------------------
READ_TOOLS = {"read_file", "list_directory", "grep_files", "glob_files", "scan_project", "rag_search",
              "recall_memory", "load_skill"}
WRITE_TOOLS = {"edit_file", "write_file"}
EXEC_TOOLS = {"run_shell", "run_python", "run_file"}
WEB_TOOLS = {"web_search", "web_fetch"}
NEUTRAL_TOOLS = {"update_plan", "remember", "rag_index"}  # no filesystem risk beyond their own store
# Void editor control: opening/switching tabs is passive; closing, saving and
# the terminal change things the user is looking at.
EDITOR_TOOLS = {"open_file", "new_tab", "switch_tab", "close_tab", "save_file",
                "open_terminal", "run_editor_command"}
EDITOR_PASSIVE = {"open_file", "new_tab", "switch_tab"}

# ---------------------------------------------------------------------------
# Dangerous shell commands (confirmation required)
# ---------------------------------------------------------------------------
SHELL_DANGER = [
    r"\brm\s+(-\w*\s+)*-\w*[rf]", r"\brm\s+--(recursive|force)", r"\bmkfs\b", r"\bdd\s+if=",
    r">\s*/dev/sd", r"\bshred\b", r"\btruncate\b", r":\(\)\s*\{\s*:\|:",
    r"\bgit\s+reset\s+--hard", r"\bgit\s+clean\s+-\w*f",
    r"\bgit\s+push\b[^\n]*(--force|\s-f\b)", r"\bgit\s+checkout\s+--\s", r"\bgit\s+restore\s+(?!--staged)[^-\s]",
    r"\bchmod\s+-R\b", r"\bchown\s+-R\b", r"\bshutdown\b", r"\breboot\b", r"\bkillall\b", r"\bpkill\b",
    r"\bkill\s+-9\b", r"\bnmcli\b", r"\biptables\b", r"\bnft\b", r"\bufw\b", r"\bip\s+(link|addr|route)\b",
    r"\bsystemctl\s+(stop|disable|mask|restart|enable|start)\b", r"\bresolvectl\b",
    r"\b(curl|wget)\b[^\n]*\|\s*(sudo\s+)?(bash|sh|zsh|fish)", r"\bsudo\b", r"\bdoas\b",
    r"\bmv\b[^\n]*\s+/dev/null", r"\bfind\b[^\n]*\s-delete\b", r"\bxargs\b[^\n]*\brm\b",
    # package installs change the system
    r"\bpip3?\s+install\b", r"\buv\s+(pip\s+)?(install|add)\b", r"\bnpm\s+(i|install|add)\b",
    r"\bpnpm\s+(i|install|add)\b", r"\byarn\s+add\b", r"\bcargo\s+install\b", r"\bpacman\s+-S\b",
    r"\b(yay|paru)\b", r"\bapt(-get)?\s+install\b", r"\bgo\s+install\b", r"\bgem\s+install\b",
]
SHELL_DANGER_RE = re.compile("|".join(SHELL_DANGER))

# Auto mode approves confirmations, but never these. Catastrophic, hard to
# undo, or system-wide in a way that can strand the machine. Keep this a hard
# floor: it is deliberately narrower than SHELL_DANGER.
AUTO_HARD_FLOOR = [
    r"\bmkfs(?:\.\w+)?\b", r"\bwipefs\b", r"\bdd\b[^\n]*\bof=/dev/(?:sd|nvme|hd|vd|disk)",
    r">\s*/dev/(?:sd|nvme|hd|vd|disk)",
    r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:",                       # fork bomb
    # deleting a whole root-ish path, not a project subdirectory
    r"\brm\s+(?:-\S+\s+)*-\S*[rf]\S*\s+(?:--\s+)?(?:"
    r"/(?:\s|$|\*)|~/?\s*$|\$HOME/?\s*$|\./?\s*$|/\*|\*|"
    r"/(?:etc|usr|boot|dev|sys|var|root)(?:/|\s|$)|/home(?:\s|$))",
    r"\bch(?:mod|own)\s+-R\b[^\n]*\s/(?:\s|$)",
    r"\b(?:shutdown|reboot|poweroff|halt)\b",
    r"\bsystemctl\s+(?:poweroff|reboot|halt|suspend|hibernate)\b",
    r"\b(?:nmcli|iptables|nft|ufw|resolvectl)\b",                      # can cut the network
    r"\bip\s+(?:link|addr|route)\b",
    r"shutil\.rmtree\(\s*['\"](?:/|~|\.)['\"]",
]
AUTO_HARD_FLOOR_RE = re.compile("|".join(AUTO_HARD_FLOOR), re.IGNORECASE)

# Arbitrary Python can reach the system through paths that never look like a
# shell command. In auto mode, code that names a system path *and* does a
# destructive thing with it still asks; a plain read/print does not.
SYSTEM_PATH_RE = re.compile(
    r"['\"](?:/(?:etc|usr|boot|dev|sys|var|root)(?:/|['\"]|$)|~|\$HOME)", re.IGNORECASE)
PY_SYSTEM_RISK_RE = re.compile(
    r"rmtree|os\.remove|os\.unlink|os\.rmdir|\.unlink\(|\.rmdir\(|\bopen\(|write_text|"
    r"write_bytes|subprocess|os\.system|os\.popen|shutil\.(?:move|rmtree)|"
    r"os\.(?:rename|replace)")

PY_DANGER_RE = re.compile(
    r"shutil\.rmtree|os\.remove|os\.unlink|os\.rmdir|os\.removedirs|\.unlink\(|\.rmdir\(|"
    r"subprocess\.|os\.system|os\.popen|shutil\.move|os\.rename|os\.replace"
)

# ---------------------------------------------------------------------------
# Sensitive locations
# ---------------------------------------------------------------------------
_HOME = Path.home()
SENSITIVE_DIRS = [_HOME / ".ssh", _HOME / ".gnupg", _HOME / ".password-store", _HOME / ".mozilla",
                  _HOME / ".config" / "google-chrome", _HOME / ".config" / "chromium",
                  _HOME / ".config" / "BraveSoftware", _HOME / ".aws", _HOME / ".kube", _HOME / ".docker",
                  Path("/etc/shadow"), Path("/etc/gshadow")]
SENSITIVE_NAME_RE = re.compile(
    r"(^\.env(\..*)?$|\.pem$|\.key$|\.p12$|\.pfx$|^id_(rsa|ed25519|ecdsa|dsa)(\.pub)?$|^\.netrc$|^credentials(\.json)?$)"
)

# ---------------------------------------------------------------------------
# Secret redaction — applied before anything is stored (memory, saves, reports)
# ---------------------------------------------------------------------------
SECRET_PATTERNS = [
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S)),
    ("aws_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b")),
    ("openai_style_key", re.compile(r"\bsk-[A-Za-z0-9_\-]{20,}\b")),
    ("slack_token", re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}\b")),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")),
    ("assignment", re.compile(r"(?i)(\b[A-Z0-9_]*(?:SECRET|TOKEN|PASSWORD|PASSWD|API_KEY|APIKEY)[A-Z0-9_]*\s*[=:]\s*)([^\s\"',;\\]+)")),
]


def redact(text: str) -> str:
    """Replace detected secrets before anything is stored."""
    for kind, rx in SECRET_PATTERNS:
        if kind == "assignment":
            text = rx.sub(lambda m: m.group(1) + "[REDACTED:secret]", text)
        else:
            text = rx.sub(f"[REDACTED:{kind}]", text)
    return text


# ---------------------------------------------------------------------------
# Arwen's own code — she may edit it, but never silently
# ---------------------------------------------------------------------------
REPO = Path(__file__).resolve().parent


def is_protected(path: Path) -> bool:
    p = Path(path).resolve()
    return p == REPO or REPO in p.parents


def _inside(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


class Safety:
    def __init__(self, roots: list[Path]):
        self.roots = [Path(r).resolve() for r in roots]
        self.audit: list[dict] = []
        # Self-edit grant: only ever set by a user-typed /selfedit command,
        # never by model output. {"description", "pre_hash", "granted_at"}
        self.selfedit: dict | None = None

    # --- self-edit grant lifecycle (user commands only) ---
    def grant_selfedit(self, description: str, pre_hash: str) -> None:
        self.selfedit = {"description": description, "pre_hash": pre_hash,
                         "granted_at": time.time()}
        self._log("selfedit_grant", description=description, pre_hash=pre_hash)

    def revoke_selfedit(self) -> bool:
        was_active = self.selfedit is not None
        if was_active:
            self._log("selfedit_revoke")
        self.selfedit = None
        return was_active

    # --- classification ---
    def resolve(self, path: str, cwd: Path | None = None) -> Path:
        p = Path(path).expanduser()
        if not p.is_absolute():
            p = (cwd or (self.roots[0] if self.roots else Path.cwd())) / p
        return p.resolve()

    def in_roots(self, p: Path) -> bool:
        return any(_inside(p, r) for r in self.roots)

    @staticmethod
    def is_sensitive(p: Path) -> bool:
        return any(_inside(p, d) for d in SENSITIVE_DIRS) or bool(SENSITIVE_NAME_RE.search(p.name))

    # --- gating ---
    def blocked(self, mode: str, tool: str) -> str | None:
        """Plan mode is read-only: write/exec tools are refused outright."""
        if mode == "plan" and (tool in WRITE_TOOLS or tool in EXEC_TOOLS or
                               (tool in EDITOR_TOOLS and tool not in EDITOR_PASSIVE)):
            return ("Blocked: plan mode is read-only. Investigate with read/web tools, "
                    "then present the plan and ask the user to approve it.")
        return None

    def needs_confirmation(self, tool: str, args: dict) -> str | None:
        """Return a human-readable description if this call needs the user's OK."""
        if tool in WEB_TOOLS or tool in NEUTRAL_TOOLS:
            return None

        if tool in READ_TOOLS:
            p = self.resolve(str(args.get("path", ".")))
            if self.is_sensitive(p):
                return f"read of a sensitive location: {p}"
            if not self.in_roots(p):
                return f"read outside the working roots: {p}"
            return None

        if tool in WRITE_TOOLS:
            p = self.resolve(str(args.get("path", "")))
            if is_protected(p):
                if self.selfedit:
                    return None  # under an explicit /selfedit grant
                return (f"write to Arwen's own source: {p}.\n"
                        "  (She never edits herself without your explicit OK — grant it with /selfedit <what & why>.)")
            if not self.in_roots(p):
                return f"write outside the working roots: {p}"
            if self.is_sensitive(p):
                return f"write to a sensitive file: {p}"
            return None

        if tool in EXEC_TOOLS:
            text = str(args.get("command") or args.get("code") or
                       ((str(args.get("path", "")) + " " + str(args.get("args", ""))).strip()))
            cwd = str(args.get("cwd") or "").strip()
            if cwd:
                cp = self.resolve(cwd)
                if not self.in_roots(cp):
                    return f"run outside the working roots: {cp}"
            if tool == "run_file":
                rp = self.resolve(str(args.get("path", "")))
                if not self.in_roots(rp):
                    return f"run a file outside the working roots: {rp}"
                if self.is_sensitive(rp):
                    return f"run a sensitive file: {rp}"
            if not self.selfedit and any(is_protected(self.resolve(tok, self.roots[0]))
                                          for tok in _pathlike_tokens(text)):
                return ("command appears to touch Arwen's own source "
                        "(grant it with /selfedit <what & why> if intended)")
            danger = SHELL_DANGER_RE.search(text) if tool == "run_shell" else PY_DANGER_RE.search(text)
            if danger is None:
                danger = AUTO_HARD_FLOOR_RE.search(text)
            if danger:
                return f"dangerous {'command' if tool == 'run_shell' else 'Python'}: {danger.group(0)!r}"
            return None

        if tool == "save_file":
            path = str(args.get("path") or "").strip()
            if not path:
                return None
            p = self.resolve(path)
            if not self.in_roots(p):
                return f"save outside the working roots: {p}"
            if self.is_sensitive(p):
                return f"save to a sensitive file: {p}"
            return None

        return None

    def check(self, mode: str, tool: str, args: dict) -> tuple[str, str | None]:
        """Gate one tool call. Returns (verdict, reason): allow | blocked | confirm | deny."""
        if block := self.blocked(mode, tool):
            self._log("blocked", tool=tool, reason=block)
            return "blocked", block
        need = self.needs_confirmation(tool, args)
        if need:
            if mode == "auto" and not self.is_critical(tool, args):
                self._log("auto_allow", tool=tool, reason=need)
                return "allow", None
            self._log("confirm", tool=tool, reason=need)
            return "confirm", need
        self._log("allow", tool=tool)
        return "allow", None

    def is_critical(self, tool: str, args: dict) -> bool:
        """True when a confirmation must survive auto mode.

        The hard floor: sensitive files, Arwen's own source without a
        /selfedit grant, and catastrophic system commands. Everything else
        that would normally ask is safe for auto mode to approve.
        """
        path_tools = READ_TOOLS | WRITE_TOOLS | {"save_file"}
        if tool in path_tools:
            p = self.resolve(str(args.get("path", ".")))
            if self.is_sensitive(p):
                return True
            if tool in WRITE_TOOLS or tool == "save_file":
                if is_protected(p) and not self.selfedit:
                    return True
            return False
        if tool in EXEC_TOOLS:
            text = str(args.get("command") or args.get("code") or
                       ((str(args.get("path", "")) + " " + str(args.get("args", ""))).strip()))
            if tool == "run_file" and self.is_sensitive(self.resolve(str(args.get("path", "")))):
                return True
            if not self.selfedit and any(is_protected(self.resolve(tok, self.roots[0]))
                                          for tok in _pathlike_tokens(text)):
                return True
            if tool == "run_python" and SYSTEM_PATH_RE.search(text) and PY_SYSTEM_RISK_RE.search(text):
                return True
            return bool(AUTO_HARD_FLOOR_RE.search(text))
        return False

    def _log(self, event: str, **data) -> None:
        self.audit.append({"event": event, "ts": time.time(), **data})


def _pathlike_tokens(text: str) -> list[str]:
    """Rough path tokens in a command, for the protected-root check."""
    return [t for t in re.split(r"[\s'\"|;&]+", text) if "/" in t or t.startswith(".")]
