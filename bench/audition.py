"""Listen to the voice cast and pick by ear. Run with the scratch venv:

  ~/.cache/arwen/scratch-tts/venv/bin/python bench/audition.py           # score sheet
  ~/.cache/arwen/scratch-tts/venv/bin/python bench/audition.py --blind   # shuffled, letters only
  ~/.cache/arwen/scratch-tts/venv/bin/python bench/audition.py --play velvet          # one voice
  ~/.cache/arwen/scratch-tts/venv/bin/python bench/audition.py --play velvet question  # one line

The winner is saved to ~/.config/arwen/voice.json (0600) — nothing else is written,
and the samples stay in the local cache, never committed.
"""

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from bench.measure_tts import LINES
from bench.voice_cast import CAST, SAMPLES, PICK

PLAYER = shutil.which("paplay") or shutil.which("aplay")


def play(path: Path) -> None:
    if not PLAYER:
        sys.exit(f"no audio player found (need paplay or aplay); tried to play {path}")
    subprocess.run([PLAYER, str(path)], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def play_voice(vid: str, line: str | None = None) -> None:
    keys = [line] if line else list(LINES)
    for key in keys:
        path = SAMPLES / f"{vid}_{key}.wav"
        if not path.exists():
            sys.exit(f"missing sample {path}\nrender first: "
                     f"{Path.home() / '.cache/arwen/scratch-tts/venv/bin/python'} "
                     f"{ROOT / 'bench/voice_cast.py'} render")
        play(path)
        if line is None:
            time.sleep(0.4)


def score_sheet(blind: bool) -> str:
    """Play every voice over the five lines, collect 0-5 scores, return the winner."""
    cast = list(CAST)
    if blind:
        random.shuffle(cast)
        labels = {v[0]: chr(ord("A") + i) for i, v in enumerate(cast)}
        print("\nBLIND MODE — you'll hear A, B, C … Reveal at the end.\n")
    else:
        labels = {v[0]: v[0] for v in cast}

    scores: dict[str, float] = {}
    for vid, persona, _spec, speed, lang in cast:
        label = labels[vid]
        print(f"— Voice {label} " + (f"({persona}, {lang}, speed {speed})" if not blind else ""))
        play_voice(vid)
        while True:
            raw = input(f"   score {label} 0-5 (Enter=again, s=skip): ").strip().lower()
            if raw == "":
                play_voice(vid)
            elif raw == "s":
                scores[vid] = -1.0
                break
            else:
                try:
                    scores[vid] = max(0.0, min(5.0, float(raw)))
                    break
                except ValueError:
                    print("   0-5, Enter, or s")
        print()

    order = sorted(scores, key=lambda v: -scores[v])
    print("=== results ===")
    for vid in order:
        name = labels[vid] if blind else vid
        print(f"  {name:9s} {scores[vid]:.1f}")
    if blind:
        print("reveal:")
        for vid in order:
            print(f"  {labels[vid]} = {vid}")
    win = order[0]
    if scores[win] < 0:
        print("everything skipped — nothing saved.")
        return "", []
    if input(f"save winner '{win}' (top ranks as favorites) to {PICK}? [Y/n] ").strip().lower() not in ("", "y", "yes"):
        return "", []
    return win, order


def save_pick(default_vid: str, favorites: list[str] | None = None) -> None:
    """Write the voice config: default voice + the favorites you can swap between.
    First favorite is the default; `/voice <name>` (once built) swaps the rest."""
    favorites = favorites or [default_vid]
    if default_vid not in favorites:
        favorites = [default_vid, *favorites]
    by_id = {v[0]: v for v in CAST}
    for vid in favorites:
        if vid not in by_id:
            sys.exit(f"unknown voice '{vid}' — see bench/voice_cast.py list")
    PICK.parent.mkdir(parents=True, exist_ok=True)
    voices = {}
    for vid in favorites:
        _, persona, spec, speed, lang = by_id[vid]
        voices[vid] = {"persona": persona,
                       "spec": list(spec) if isinstance(spec, tuple) else spec,
                       "speed": speed, "lang": lang}
    PICK.write_text(json.dumps({
        "engine": "kokoro-82M",
        "default": default_vid,
        "favorites": favorites,
        "voices": voices,
        "chosen_at": datetime.now().isoformat(timespec="seconds"),
    }, indent=2))
    os.chmod(PICK, 0o600)
    print(f"saved -> {PICK}")
    print(f"  default:   {default_vid}")
    print(f"  favorites: {', '.join(favorites)}  (swap with /voice <name> once built)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--blind", action="store_true")
    ap.add_argument("--play", nargs="+", metavar=("VOICE", "LINE"))
    ap.add_argument("--pick", nargs="+", metavar="VOICE",
                    help="save without the score sheet: first voice = default, "
                         "the rest are favorites you can swap between")
    args = ap.parse_args()

    if args.pick:
        save_pick(args.pick[0], args.pick[1:])
        return

    if args.play:
        vid = args.play[0]
        if vid not in {v[0] for v in CAST}:
            sys.exit(f"unknown voice '{vid}' — see bench/voice_cast.py list")
        play_voice(vid, args.play[1] if len(args.play) > 1 else None)
        return

    winner = score_sheet(args.blind)
    if winner:
        order = winner[1] if isinstance(winner, tuple) else [winner]
        save_pick(order[0], order)


if __name__ == "__main__":
    main()
