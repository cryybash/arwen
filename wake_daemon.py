"""Arwen's doorbell — the 24/7 wake listener.

Pipeline position: runs OUTSIDE the REPL (systemd user service). mic →
Silero VAD → Parakeet → wake gate ("Arwen"); on a hit it launches the full
REPL in a terminal window with the spoken command as her first turn
(ARWEN_WAKE_COMMAND env), then stands down while the REPL owns the mic and
resumes listening when it exits.

Design points:
- Local-only and quiet by default: VAD + Parakeet on CPU, nothing written to
  disk, journal logs carry metadata only (transcript detail needs
  ARWEN_VOICE_DEBUG, like the rest of the ears).
- The mic is never held twice: the daemon listens only while no interactive
  arwen.py is running. The REPL itself (activation "wake" in voice.json)
  hears "Arwen …" while it lives; when it exits, the doorbell takes back over.
- Terminal: kitty (Hyprland default here) → alacritty → loud failure log.
  Unit: ~/.config/systemd/user/arwen-wake.service, Restart=always.

Usage: venv/bin/python wake_daemon.py   (or systemctl --user start arwen-wake)
"""

import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import listen
import voice

HERE = Path(__file__).resolve().parent
CYCLE_S = 60
POLL_S = 1.0       # how fast the doorbell hands the mic to a starting REPL


def terminal_launch_cmd() -> list[str] | None:
    """Best available terminal prefix for launching a REPL window."""
    if shutil.which("kitty"):
        return ["kitty"]
    if shutil.which("alacritty"):
        return ["alacritty", "-e"]
    return None


def repl_running() -> bool:
    """Is an interactive arwen.py alive? Headless --task runs don't count:
    they never hold the mic."""
    try:
        out = subprocess.run(["pgrep", "-af", r"arwen\.py"],
                              capture_output=True, text=True)
    except FileNotFoundError:
        return False
    for line in out.stdout.splitlines():
        if line.strip() and "--task" not in line:
            return True
    return False


def launch_repl(text: str) -> bool:
    """Open a terminal window running the full REPL; `text` (already
    wake-gated) becomes her first turn via ARWEN_WAKE_COMMAND."""
    prefix = terminal_launch_cmd()
    if prefix is None:
        print("[wake] no terminal found (need kitty or alacritty) — "
              "cannot open the REPL", flush=True)
        return False
    env = dict(os.environ)
    env["ARWEN_WAKE_COMMAND"] = text   # empty → REPL greets + arms one follow-up
    subprocess.Popen(prefix + [sys.executable, str(HERE / "arwen.py")],
                     cwd=str(HERE), env=env, start_new_session=True)
    return True


def wait_or_yield(fired: threading.Event, cycle_s: float, poll_s: float = POLL_S,
                  repl_check=None) -> bool:
    """Wait for the wake word, but give the mic up within ~poll_s when a REPL
    starts: its ears need the (exclusive) ALSA device, and holding it for a
    whole cycle left F9 and the REPL's wake mode deaf. True = wake word heard."""
    repl_check = repl_check or repl_running
    deadline = time.monotonic() + cycle_s
    while time.monotonic() < deadline:
        if fired.wait(timeout=poll_s):
            return True
        if repl_check():
            return False
    return False


def main() -> int:
    cfg = voice.load_config()
    device = cfg.get("input_device")
    wake_words = cfg.get("wake_words") or ["arwen"]
    fired = threading.Event()
    spoken: dict[str, str] = {}
    empty_streak = {"n": 0}

    def on_command(text: str) -> None:
        spoken["text"] = text
        fired.set()

    def on_reject(text: str) -> None:
        """Garbage-mode tell: the flaky mic closes utterances that transcribe
        to nothing at all. Warn once per streak — metadata only, no content."""
        if not text.strip():
            empty_streak["n"] += 1
            if empty_streak["n"] >= 5:
                print("[wake] five empty transcripts in a row — the mic is "
                      "probably delivering garbage again (replug it)", flush=True)
                empty_streak["n"] = 0
        else:
            empty_streak["n"] = 0

    mic_state = {"err": None}

    def on_mic(err: str | None) -> None:
        """Log mic outages on change only — every cycle rebuilds the ears."""
        if err == mic_state["err"]:
            return
        mic_state["err"] = err
        print(f"[wake] mic unavailable: {err}" if err else "[wake] mic back — listening",
              flush=True)

    # One Parakeet for the daemon's lifetime: a fresh Ears per cycle used to
    # load a fresh 600 MB model each time it heard anything (11 GB RSS seen).
    transcriber = listen.Transcriber()

    print(f"[wake] doorbell up — listening for {'/'.join(wake_words)} on "
          f"{device or 'the system default mic'}", flush=True)
    while True:
        if repl_running():
            time.sleep(5)          # the REPL's own ears own the mic
            continue
        fired.clear()
        ears = listen.Ears(transcriber=transcriber, glossary=[], mode="wake",
                           wake_words=wake_words, on_command=on_command,
                           is_busy=lambda: False, on_reject=on_reject, on_mic=on_mic,
                           source_factory=lambda: listen.ArecordSource(device=device))
        if not ears.start():
            print(f"[wake] mic unavailable: {ears._error or 'no device'} — "
                  "retrying in 10 s", flush=True)
            time.sleep(10)
            continue
        hit = wait_or_yield(fired, CYCLE_S)
        try:
            ears.stop(timeout=10)
        except RuntimeError as e:
            print(f"[wake] {e} — rebuilding the ears", flush=True)
            time.sleep(10)
            continue
        if not hit:
            continue               # straight back to listening: no deaf gap
        if launch_repl(spoken.get("text", "")):
            print("[wake] REPL launched — standing down while it runs", flush=True)
        time.sleep(5)              # boot grace: next loop sees the REPL and idles
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
