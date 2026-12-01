"""Arwen configuration: ~/.config/arwen/config.json (owner-only, 0600).

Precedence: ARWEN_* env vars > saved config > built-in defaults.

The local Ollama model qwen36-35b-a3b-heretic is the built-in default and the
permanent fallback. 9router models are opt-in: pick one with /model after
connecting a key with /9router. If the router fails, Arwen falls back to the
local default automatically.

A configured Ollama URL that points back at this machine (its own hostname,
LAN address, or Tailscale IP) resolves to localhost, so the machine that hosts
the model always runs it natively; only genuinely remote callers use the
network.
"""

import json
import os
import socket
import subprocess
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

DEFAULT_MODEL_ID = "qwen36-35b-a3b-heretic:latest"
DEFAULT_MODEL = f"ollama:{DEFAULT_MODEL_ID}"


def config_dir() -> Path:
    """~/.config/arwen (overridable with ARWEN_CONFIG_DIR, resolved at call time)."""
    return Path(os.environ.get("ARWEN_CONFIG_DIR", Path.home() / ".config" / "arwen"))


def config_path() -> Path:
    return config_dir() / "config.json"


_own_hosts: set[str] | None = None


def own_hosts() -> set[str]:
    """Hostnames/IPs that mean 'this machine' (hostname, LAN, Tailscale)."""
    global _own_hosts
    if _own_hosts is not None:
        return _own_hosts
    hosts = {"localhost", "127.0.0.1", "::1", "0.0.0.0"}
    try:
        name = socket.gethostname()
        hosts.add(name.lower())
        for info in socket.getaddrinfo(name, None):
            hosts.add(str(info[4][0]).lower())
    except OSError:
        pass
    try:
        out = subprocess.run(["tailscale", "ip", "-4"], capture_output=True,
                             text=True, timeout=2)
        if out.returncode == 0:
            hosts.update(ip.strip().lower() for ip in out.stdout.split() if ip.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    _own_hosts = hosts
    return hosts


def local_ollama_url(url: str) -> str:
    """Rewrite an endpoint that points back at this machine to localhost.

    The same config is often shared between the box that hosts Ollama and a
    laptop that reaches it over Tailscale.  On the host, a URL using its own
    Tailscale/LAN address would take the slow path through the tunnel; here it
    becomes the plain local socket.  Any other host is returned untouched.
    """
    try:
        parts = urlsplit(url)
    except ValueError:
        return url
    host = (parts.hostname or "").lower()
    if host not in own_hosts():
        return url
    netloc = "localhost" if parts.port is None else f"localhost:{parts.port}"
    return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))

DEFAULTS = {
    "model": DEFAULT_MODEL,            # current model, "provider:id"
    "think": "high",                   # reasoning level: off | low | medium | high
    "ollama_url": "http://localhost:11434",
    "num_ctx": 20480,
    "keep_alive": "30m",               # don't unload the model mid-project
    "router_url": "http://localhost:20128",   # 9router (OpenAI-compatible gateway)
    "router_key": "",                          # API key; stored 0600, never echoed
    "btw_model": None,                 # optional separate model for /btw
    "theme": "auto",                   # REPL skin: auto | stardrift | widow | fernlight
    "auto_compact": True,              # summarize old turns when the window fills
    "compact_at": 0.55,                # fraction of num_ctx that triggers compaction
    "max_tool_rounds": 96,             # hard safety cap per user turn (compaction lets it continue)
}


def parse_model(spec: str) -> tuple[str, str]:
    """'ollama:qwen3:14b' → ('ollama', 'qwen3:14b'); '9router:xyz' → ('9router', 'xyz').
    A bare id is treated as an Ollama model."""
    if spec.startswith("9router:"):
        return "9router", spec[len("9router:"):]
    if spec.startswith("ollama:"):
        return "ollama", spec[len("ollama:"):]
    return "ollama", spec


def format_model(provider: str, model_id: str) -> str:
    return f"{provider}:{model_id}"


def load() -> dict:
    cfg = dict(DEFAULTS)
    try:
        saved = json.loads(config_path().read_text())
        if isinstance(saved, dict):
            cfg.update({k: v for k, v in saved.items() if k in DEFAULTS})
    except (OSError, ValueError):
        pass
    # Env overrides
    if v := os.environ.get("ARWEN_MODEL"):
        cfg["model"] = v
    if v := os.environ.get("ARWEN_THINK"):
        cfg["think"] = v
    explicit_url = os.environ.get("ARWEN_OLLAMA_URL")
    if explicit_url:
        cfg["ollama_url"] = explicit_url
    if cfg["ollama_url"] != DEFAULTS["ollama_url"]:
        # Native-first: a URL aimed at this very machine (own hostname, LAN
        # address, or Tailscale IP) collapses to localhost, whether it came
        # from the saved config or the environment.  Remote hosts are untouched.
        cfg["ollama_url"] = local_ollama_url(cfg["ollama_url"])
    if v := os.environ.get("ARWEN_NUM_CTX"):
        try:
            cfg["num_ctx"] = int(v)
        except ValueError:
            pass
    if v := os.environ.get("ARWEN_9ROUTER_URL"):
        cfg["router_url"] = v
    if v := os.environ.get("ARWEN_THEME"):
        cfg["theme"] = v
    if v := os.environ.get("ARWEN_AUTO_COMPACT"):
        cfg["auto_compact"] = v.strip().lower() not in ("0", "false", "off", "no")
    if v := os.environ.get("ARWEN_COMPACT_AT"):
        try:
            cfg["compact_at"] = float(v)
        except ValueError:
            pass
    if v := os.environ.get("ARWEN_MAX_TOOL_ROUNDS"):
        try:
            cfg["max_tool_rounds"] = int(v)
        except ValueError:
            pass
    if v := os.environ.get("ARWEN_9ROUTER_KEY"):
        cfg["router_key"] = v
    return cfg


def save(cfg: dict) -> Path:
    cdir = config_dir()
    cdir.mkdir(parents=True, exist_ok=True)
    os.chmod(cdir, 0o700)
    tmp = cdir / "config.json.tmp"
    tmp.write_text(json.dumps(cfg, indent=2))
    os.chmod(tmp, 0o600)
    tmp.replace(cdir / "config.json")
    return cdir / "config.json"
