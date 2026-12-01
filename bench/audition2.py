"""Audition round 2 — the expressive voice. The user picks by ear, same flow as
round 1 (bench/audition.py). Run with the scratch venv:

  ~/.cache/arwen/scratch-tts/venv/bin/python bench/audition2.py render   # make the samples
  ~/.cache/arwen/scratch-tts/venv/bin/python bench/audition2.py          # score sheet
  ~/.cache/arwen/scratch-tts/venv/bin/python bench/audition2.py --blind  # letters only
  ~/.cache/arwen/scratch-tts/venv/bin/python bench/audition2.py --play studio_heart question

The question this round answers (HANDOFF "Expression/emotion"): Chatterbox's stock
timbre is NOT heart/lily, so we render the five lines flat (Kokoro, the current
default behaviour) against expressive (Chatterbox-Turbo, the speech director
driving per-sentence exaggeration/cfg_weight) in two timbres — the stock synthetic
reference and heart/lily cloned *from clips we rendered ourselves* (never a real
person's voice). References live in the local cache; only the pick is saved.

Candidates:
  kokoro_heart   flat Kokoro, pacing off — the monotone baseline (current default)
  kokoro_lily    flat Kokoro, the British alternate
  studio_heart   Chatterbox-Turbo, heart timbre (cloned from our own render)
  studio_lily    Chatterbox-Turbo, lily timbre (cloned from our own render)
  studio_stock   Chatterbox-Turbo, the stock synthetic reference (bf_emma render)

A studio win saves engine=chatterbox-turbo + the reference wav (0600) so the live
path uses it; a flat win keeps engine=kokoro-82M (pacing-only emotion stays on).
"""

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import soundfile as sf

from bench.measure_tts import LINES
from voice import (CHATTERBOX_EMOTION, KOKORO_PACE, PAUSE_AFTER, SAMPLE_RATE,
                   KokoroEngine, direct_emotion, split_sentences, to_pcm16)

SCRATCH = Path.home() / ".cache/arwen/scratch-tts"
SAMPLES = SCRATCH / "samples" / "audition2"
REFS = SCRATCH / "samples" / "studio_refs"
PICK = Path(os.environ.get("ARWEN_VOICE_FILE", Path.home() / ".config/arwen/voice.json"))
REF_DIR = Path.home() / ".cache/arwen/voice-refs"

FLAT_VOICES = {"kokoro_heart": ("heart", "af_heart", 1.00, "en-us"),
               "kokoro_lily": ("lily", "bf_lily", 0.95, "en-gb")}
STUDIO_VOICES = {"studio_heart": "heart", "studio_lily": "lily", "studio_stock": "bf_emma"}
PERSONAS = {"kokoro_heart": "flat Kokoro — warm, the monotone baseline",
            "kokoro_lily": "flat Kokoro — British, light",
            "studio_heart": "Chatterbox studio — heart timbre, real emotion",
            "studio_lily": "Chatterbox studio — lily timbre, real emotion",
            "studio_stock": "Chatterbox studio — stock synthetic timbre, real emotion"}
ORDER = ["kokoro_heart", "kokoro_lily", "studio_heart", "studio_lily", "studio_stock"]

PLAYER = shutil.which("paplay") or shutil.which("aplay")


def play(path: Path) -> None:
    if not PLAYER:
        sys.exit(f"no audio player found (need paplay or aplay); wanted {path}")
    subprocess.run([PLAYER, str(path)], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def ffmpeg_atempo(pcm: bytes, sr: int, speed: float) -> bytes:
    """Pitch-preserving pace, the same pass the live player uses."""
    if abs(speed - 1.0) < 1e-3:
        return pcm
    p = subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "s16le", "-ar", str(sr), "-ac", "1", "-i", "pipe:0",
         "-filter:a", f"atempo={speed}", "-f", "s16le", "-ar", str(sr), "-ac", "1", "pipe:1"],
        input=pcm, capture_output=True, check=True)
    return p.stdout


def render_refs(kokoro: KokoroEngine) -> None:
    """One reference clip per studio voice, from our own Kokoro renders only."""
    REFS.mkdir(parents=True, exist_ok=True)
    for vid, spec, lang in (("heart", "af_heart", "en-us"), ("lily", "bf_lily", "en-gb"),
                            ("bf_emma", "bf_emma", "en-gb")):
        path = REFS / f"{vid}_ref.wav"
        if path.exists():
            continue
        audio, sr = kokoro.synthesize(LINES["long"], spec, lang)
        sf.write(str(path), audio, sr)
        print(f"  ref: {path} ({len(audio) / sr:.1f}s)")


def kokoro_flat(kokoro: KokoroEngine, cid: str, key: str, text: str) -> Path:
    _, spec, speed, lang = FLAT_VOICES[cid]
    parts = []
    for s in split_sentences(text):
        audio, sr = kokoro.synthesize(s.strip(), spec, lang)
        parts.append(audio)
        parts.append(np.zeros(int(sr * 0.25), dtype=np.float32))  # the old flat beat
    pcm = to_pcm16(np.concatenate(parts))
    out = SAMPLES / f"{cid}_{key}.wav"
    sf.write(str(out), np.frombuffer(ffmpeg_atempo(pcm, sr, speed), dtype="<i2"), sr)
    return out


def studio_expressive(cid: str, key: str, text: str, ref: Path, tts) -> Path:
    """Per-sentence: the director tags the emotion, Chatterbox acts it, the
    inter-sentence pause comes from PAUSE_AFTER — the exact live pipeline."""
    sr = int(tts.sr)
    parts = []
    for s in split_sentences(text):
        s = s.strip()
        if not s:
            continue
        emo = direct_emotion(s)
        wav = tts.generate(s, audio_prompt_path=str(ref), **CHATTERBOX_EMOTION[emo])
        parts.append(wav.squeeze(0).cpu().numpy())
        parts.append(np.zeros(int(sr * PAUSE_AFTER[emo]), dtype=np.float32))
    out = SAMPLES / f"{cid}_{key}.wav"
    sf.write(str(out), np.concatenate(parts), sr)
    return out


def render() -> None:
    SAMPLES.mkdir(parents=True, exist_ok=True)
    print("loading Kokoro (flat candidates + references)…")
    kokoro = KokoroEngine(models_dir=SCRATCH / "models")
    render_refs(kokoro)
    for cid in FLAT_VOICES:
        for key, text in LINES.items():
            kokoro_flat(kokoro, cid, key, text)
        print(f"  rendered {cid}")
    del kokoro                                    # keep the card clear for chatterbox

    print("loading Chatterbox-Turbo on CUDA…")
    from voice import shim_chatterbox
    shim_chatterbox()
    from chatterbox.tts_turbo import ChatterboxTurboTTS
    tts = ChatterboxTurboTTS.from_pretrained(device="cuda")
    tts.generate("Warm up.", audio_prompt_path=str(REFS / "bf_emma_ref.wav"))
    for cid, ref_vid in STUDIO_VOICES.items():
        ref = REFS / f"{ref_vid}_ref.wav"
        for key, text in LINES.items():
            studio_expressive(cid, key, text, ref, tts)
        print(f"  rendered {cid} (ref {ref.name})")
    print(f"done — samples in {SAMPLES}")


def play_candidate(cid: str, line: str | None = None) -> None:
    keys = [line] if line else list(LINES)
    for key in keys:
        path = SAMPLES / f"{cid}_{key}.wav"
        if not path.exists():
            sys.exit(f"missing sample {path}\nrender first: "
                     f"~/.cache/arwen/scratch-tts/venv/bin/python bench/audition2.py render")
        play(path)
        if line is None:
            import time
            time.sleep(0.4)


def score_sheet(blind: bool) -> list[str]:
    cast = [c for c in ORDER if (SAMPLES / f"{c}_{next(iter(LINES))}.wav").exists()]
    if blind:
        random.shuffle(cast)
        labels = {c: chr(ord("A") + i) for i, c in enumerate(cast)}
        print("\nBLIND MODE — you'll hear A, B, C … Reveal at the end.\n")
    else:
        labels = {c: c for c in cast}

    scores: dict[str, float] = {}
    for cid in cast:
        label = labels[cid]
        print(f"— Voice {label} " + (f"({PERSONAS[cid]})" if not blind else ""))
        play_candidate(cid)
        while True:
            raw = input(f"   score {label} 0-5 (Enter=again, s=skip): ").strip().lower()
            if raw == "":
                play_candidate(cid)
            elif raw == "s":
                scores[cid] = -1.0
                break
            else:
                try:
                    scores[cid] = max(0.0, min(5.0, float(raw)))
                    break
                except ValueError:
                    print("   0-5, Enter, or s")
        print()

    order = sorted(scores, key=lambda c: -scores[c])
    print("=== results ===")
    for cid in order:
        name = labels[cid] if blind else cid
        print(f"  {name:13s} {scores[cid]:.1f}")
    if blind:
        print("reveal:")
        for cid in order:
            print(f"  {labels[cid]} = {cid}")
    if scores.get(order[0], -1) < 0:
        print("everything skipped — nothing saved.")
        return []
    if input(f"save winner '{order[0]}' to {PICK}? [Y/n] ").strip().lower() not in ("", "y", "yes"):
        return []
    return order


def save_pick(winner: str, order: list[str]) -> None:
    cfg = json.loads(PICK.read_text()) if PICK.exists() else {
        "engine": "kokoro-82M", "default": "heart", "favorites": ["heart", "lily"], "voices": {}}
    cfg.setdefault("voices", {})
    if winner.startswith("studio_"):
        ref_vid = STUDIO_VOICES[winner]           # heart | lily | bf_emma
        ref = REFS / f"{ref_vid}_ref.wav"
        REF_DIR.mkdir(parents=True, exist_ok=True)
        os.chmod(REF_DIR, 0o700)
        dst = REF_DIR / f"{ref_vid}_ref.wav"
        shutil.copyfile(ref, dst)
        os.chmod(dst, 0o600)
        cfg["engine"] = "chatterbox-turbo"
        # timbre-matched picks keep their Kokoro cast id (heart/lily); the stock
        # reference rides under the current default's id.
        vid = ref_vid if ref_vid in ("heart", "lily") else cfg.get("default", "heart")
        cfg["default"] = vid
        if vid not in cfg["favorites"]:
            cfg["favorites"].append(vid)
        cfg["voices"].setdefault(vid, {})
        cfg["voices"][vid]["ref"] = str(dst)
        cfg["voices"][vid]["persona"] = PERSONAS[winner]
        print(f"studio pick: engine=chatterbox-turbo, voice '{vid}', ref {dst}")
    else:
        cfg["engine"] = "kokoro-82M"
        flat_vid = FLAT_VOICES[winner][0]
        cfg["default"] = flat_vid
        if flat_vid not in cfg["favorites"]:
            cfg["favorites"].append(flat_vid)
        print(f"flat pick: engine=kokoro-82M, voice '{flat_vid}' (pacing-only emotion)")
    cfg["audition2"] = {"winner": winner, "order": order,
                        "chosen_at": datetime.now().isoformat(timespec="seconds")}
    PICK.parent.mkdir(parents=True, exist_ok=True)
    tmp = PICK.with_suffix(".tmp")
    tmp.write_text(json.dumps(cfg, indent=2))
    os.chmod(tmp, 0o600)
    tmp.replace(PICK)
    os.chmod(PICK.parent, 0o700)
    print(f"saved -> {PICK}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("render", nargs="?", choices=["render"])
    ap.add_argument("--blind", action="store_true")
    ap.add_argument("--play", nargs="+", metavar=("VOICE", "LINE"),
                    choices=None)
    args = ap.parse_args()

    if args.render:
        render()
        return
    if args.play:
        cid = args.play[0]
        if cid not in ORDER:
            sys.exit(f"unknown candidate '{cid}' — one of {', '.join(ORDER)}")
        play_candidate(cid, args.play[1] if len(args.play) > 1 else None)
        return
    order = score_sheet(args.blind)
    if order:
        save_pick(order[0], order)


if __name__ == "__main__":
    main()
