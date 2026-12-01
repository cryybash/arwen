"""Measure TTS speed and memory. Run with the scratch voice venv, not Arwen's:

  ~/.cache/arwen/scratch-tts/venv/bin/python bench/measure_tts.py kokoro [--provider cpu|cuda]
  ~/.cache/arwen/scratch-tts/venv/bin/python bench/measure_tts.py chatterbox --provider cuda
  ~/.cache/arwen/scratch-tts/venv/bin/python bench/measure_tts.py chatterbox --provider cuda --emotions

--emotions adds the expression measurement (no numbers without one): the flat
exaggeration sweep (0.2 → 0.7 on one line) and the seven emotion presets from
voice.CHATTERBOX_EMOTION over the five lines, RTF per level, samples rendered for
the audition. Writes bench/results/tts_<engine>_<provider>_<stamp>.json and WAV
samples to ~/.cache/arwen/scratch-tts/samples/ (never committed).

Chatterbox gotchas shimmed here (scratch venv, chatterbox-tts 0.1.7 + torch 2.15):
- norm_loudness multiplies the reference wav by a np.float64 gain; numpy NEP 50
  promotes the whole wav to float64 and the fp32 model then fails downstream
  (mel matmul, RNN). Cast back to float32 at that one leak point.
- torchaudio 2.11 needs torchcodec for .save(); soundfile is already here.
"""

import argparse
import json
import resource
import subprocess
import time
from datetime import datetime
from pathlib import Path

SCRATCH = Path.home() / ".cache" / "arwen" / "scratch-tts"
OUT = Path(__file__).resolve().parent / "results"

# The five audition lines from the spec.
LINES = {
    "status": "Scout's checking the auth module. Builder is on step two of four.",
    "bad_news": "Tests are still failing. The parser drops the last line of every file, so I'm fixing that first.",
    "long": ("Here's what changed. The config loader now reads the timeout from the file instead of hard-coding it. "
             "Both projects use the same helper, and the tests cover the missing-key case. "
             "I didn't touch the deployment scripts, so those are still on the old behaviour."),
    "question": "Do you want me to commit this to a new branch, or leave it uncommitted for you to review?",
    "joke": "All twelve tests pass. I checked twice, because the first time felt suspiciously optimistic.",
}
KOKORO_FEMALE = ["af_heart", "af_bella", "af_nicole", "af_sarah", "bf_emma", "bf_isabella", "bf_alice", "bf_lily"]


def vram_used_mib() -> int:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return int(out.strip().splitlines()[0]) if out.strip() else -1


def shim_chatterbox() -> None:
    """Backwards-compat alias: the shim now lives in voice.py (single source)."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from voice import shim_chatterbox as _shim
    _shim()


def kokoro(provider: str) -> dict:
    import os
    import soundfile as sf
    if provider == "cuda":
        os.environ["ONNX_PROVIDER"] = "CUDAExecutionProvider"
    from kokoro_onnx import Kokoro

    idle = vram_used_mib()
    t0 = time.monotonic()
    tts = Kokoro(str(SCRATCH / "models" / "kokoro-v1.0.onnx"), str(SCRATCH / "models" / "voices-v1.0.bin"))
    load_s = time.monotonic() - t0
    tts.create("Warm up.", voice="af_heart", speed=1.0, lang="en-us")  # pre-warm, as Arwen would at startup

    samples = SCRATCH / "samples" / f"kokoro_{provider}"
    samples.mkdir(parents=True, exist_ok=True)
    per_line = {}
    for key, text in LINES.items():
        first_sentence = text.split(". ")[0] + "."
        t0 = time.monotonic()
        audio, sr = tts.create(first_sentence, voice="af_heart", speed=1.0, lang="en-us")
        first_s = time.monotonic() - t0
        t0 = time.monotonic()
        audio, sr = tts.create(text, voice="af_heart", speed=1.0, lang="en-us")
        synth_s = time.monotonic() - t0
        dur = len(audio) / sr
        per_line[key] = {"first_sentence_s": round(first_s, 3), "synth_s": round(synth_s, 3),
                         "audio_s": round(dur, 2), "rtf": round(synth_s / dur, 3)}
    for voice in KOKORO_FEMALE:
        for key, text in LINES.items():
            audio, sr = tts.create(text, voice=voice, speed=1.0, lang="en-gb" if voice.startswith("b") else "en-us")
            sf.write(samples / f"{voice}_{key}.wav", audio, sr)
    return {
        "engine": "kokoro-82M (kokoro-onnx, fp32)", "provider": provider, "load_s": round(load_s, 2),
        "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
        "vram_delta_mib": vram_used_mib() - idle if provider == "cuda" else 0,
        "lines": per_line,
        "mean_rtf": round(sum(v["rtf"] for v in per_line.values()) / len(per_line), 3),
        "mean_first_sentence_s": round(sum(v["first_sentence_s"] for v in per_line.values()) / len(per_line), 3),
        "voices_rendered": KOKORO_FEMALE, "samples_dir": str(samples),
    }


def chatterbox(provider: str, emotions: bool = False) -> dict:
    import sys

    import soundfile as sf
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from voice import CHATTERBOX_EMOTION, KokoroEngine, shim_chatterbox
    shim_chatterbox()
    import torch
    from chatterbox.tts_turbo import ChatterboxTurboTTS

    device = "cuda" if provider == "cuda" else "cpu"
    idle = vram_used_mib()
    t0 = time.monotonic()
    tts = ChatterboxTurboTTS.from_pretrained(device=device)
    load_s = time.monotonic() - t0
    # Reference clip: a synthetic Kokoro voice, so no real person's voice is cloned.
    ref = SCRATCH / "samples" / "kokoro_cpu" / "bf_emma_long.wav"
    if not ref.exists():                      # renders got cleaned; rebuild the ref
        eng = KokoroEngine(models_dir=SCRATCH / "models")
        audio, sr = eng.synthesize("Here's what changed. The config loader now reads the timeout "
                                   "from the file instead of hard-coding it. Both projects use the "
                                   "same helper, and the tests cover the missing-key case.",
                                   "bf_emma", "en-gb")
        ref.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(ref), audio, sr)
    tts.generate("Warm up.", audio_prompt_path=str(ref))
    samples = SCRATCH / "samples" / f"chatterbox_{provider}"
    samples.mkdir(parents=True, exist_ok=True)

    def render(text, path, **knobs):
        t0 = time.monotonic()
        wav = tts.generate(text, audio_prompt_path=str(ref), **knobs)
        synth_s = time.monotonic() - t0
        dur = wav.shape[-1] / tts.sr
        sf.write(str(path), wav.squeeze(0).cpu().numpy(), tts.sr)
        return {"synth_s": round(synth_s, 3), "audio_s": round(dur, 2), "rtf": round(synth_s / dur, 3)}

    per_line = {}
    for key, text in LINES.items():
        first_sentence = text.split(". ")[0] + "."
        per_line[key] = {"first_sentence_s": render(first_sentence, samples / f"emma-ref_{key}_fs.wav")["synth_s"]}
        per_line[key].update(render(text, samples / f"emma-ref_{key}.wav"))

    # The emotion measurement: flat exaggeration sweep, then the 7 presets.
    sweep, presets = {}, {}
    if emotions:
        for x in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
            sweep[f"x{x}"] = render(LINES["long"], samples / f"sweep_x{x}.wav", exaggeration=x, cfg_weight=0.5)
        for emo, knobs in CHATTERBOX_EMOTION.items():
            presets[emo] = {}
            for key, text in LINES.items():
                presets[emo][key] = render(text, samples / f"emo_{emo}_{key}.wav", **knobs)

    peak_vram = round(torch.cuda.max_memory_reserved() / 2**20) if device == "cuda" else 0
    return {
        "engine": "chatterbox-turbo", "provider": provider, "torch": torch.__version__, "load_s": round(load_s, 2),
        "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
        "vram_delta_mib": vram_used_mib() - idle if device == "cuda" else 0, "torch_peak_reserved_mib": peak_vram,
        "lines": per_line,
        "mean_rtf": round(sum(v["rtf"] for v in per_line.values()) / len(per_line), 3),
        "mean_first_sentence_s": round(sum(v["first_sentence_s"] for v in per_line.values()) / len(per_line), 3),
        "exaggeration_sweep": sweep,
        "emotion_presets": presets,
        "samples_dir": str(samples),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("engine", choices=["kokoro", "chatterbox"])
    ap.add_argument("--provider", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--emotions", action="store_true",
                    help="chatterbox: exaggeration sweep 0.2→0.7 + the 7 emotion presets")
    args = ap.parse_args()
    res = kokoro(args.provider) if args.engine == "kokoro" else chatterbox(args.provider, emotions=args.emotions)
    suffix = "_emotions" if args.engine == "chatterbox" and args.emotions else ""
    OUT.mkdir(exist_ok=True)
    path = OUT / f"tts_{args.engine}_{args.provider}{suffix}_{datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k not in ("lines", "emotion_presets")}, indent=2))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
