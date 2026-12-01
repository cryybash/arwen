"""GPU budget — the VRAM guard so the expressive voice engine (studio tier) can
coexist with Ollama on one card, and so voice can never break chat.

The rule from ROADMAP §10: chat is the priority. Chatterbox-Turbo needs ~4 GB
(measured, bench/results/tts_chatterbox_cuda_emotions_*.json); the guard refuses
the studio load when free VRAM is under the reserve, and the caller falls back to
Kokoro + pacing. nvidia-smi and Ollama /api/ps are the sources of truth; both are
injectable so tests run without a GPU.

Flat module, stdlib only (urllib, json, subprocess). No telemetry: the Ollama
query is localhost/ARWEN_OLLAMA_URL, nothing leaves the machine.
"""

import json
import subprocess
import urllib.request

import config

# Chatterbox-Turbo measured peak reserved is ~4 GB; ~2 GB of headroom keeps
# fragmentation and spikes from evicting Ollama's KV cache mid-turn.
DEFAULT_STUDIO_NEED_MIB = 6144


class VramError(RuntimeError):
    """The studio engine load was refused by the GPU budget."""


def nvidia_vram_mib(runner=None) -> tuple[int, int]:
    """(used, total) MiB from nvidia-smi. (-1, -1) when there is no GPU."""
    run = runner or subprocess.run
    try:
        out = run(["nvidia-smi", "--query-gpu=memory.used,memory.total",
                   "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
        line = out.stdout.strip().splitlines()[0]
        used, total = (int(x.strip()) for x in line.split(","))
        return used, total
    except Exception:
        return -1, -1


def ollama_vram_mib(url: str | None = None, fetch=None) -> int:
    """MiB of VRAM currently held by loaded Ollama models (/api/ps). 0 on any
    failure — Ollama being down must never make the guard more permissive; the
    nvidia-smi reading already reflects whatever is resident."""
    url = url or config.load()["ollama_url"]
    if fetch is None:
        def fetch(u):
            with urllib.request.urlopen(u, timeout=3) as r:   # noqa: S310 - localhost
                return json.loads(r.read())
    try:
        data = fetch(f"{url.rstrip('/')}/api/ps")
        return sum(int(m.get("size_vram", 0)) for m in data.get("models", [])) // (1024 * 1024)
    except Exception:
        return 0


class GpuBudget:
    """Decides whether a VRAM-hungry component may load right now."""

    def __init__(self, need_mib: int = DEFAULT_STUDIO_NEED_MIB,
                 nvidia=None, ollama=None):
        self.need_mib = need_mib
        self._nvidia = nvidia or nvidia_vram_mib
        self._ollama = ollama or (lambda: ollama_vram_mib())

    def free_mib(self) -> int:
        used, total = self._nvidia()
        if total <= 0:
            return -1
        return total - used

    def can_load(self, need_mib: int | None = None) -> tuple[bool, str]:
        """(ok, reason). ok=False means refuse the load; the caller must fall
        back instead of risking Ollama's residency."""
        need = self.need_mib if need_mib is None else need_mib
        free = self.free_mib()
        if free < 0:
            return False, "no NVIDIA GPU visible (nvidia-smi failed)"
        if free < need:
            held = self._ollama()
            oll = f"; Ollama holds {held} MiB" if held else ""
            return False, f"only {free} MiB free, need {need} MiB{oll}"
        return True, f"{free} MiB free of {need} needed"

    def require(self, need_mib: int | None = None) -> None:
        """can_load() as an exception — the studio engine raises VramError."""
        ok, reason = self.can_load(need_mib)
        if not ok:
            raise VramError(reason)
