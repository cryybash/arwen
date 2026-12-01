"""The voice cast for Arwen's audition.

User's direction (revised 2026-11-27): one voice keeps the FRIDAY spirit — crisp, warm,
steady mid pace, no theatrics — as the default. The rest of the cast is a set of unique
personas, all unmistakably feminine, beautiful, and sultry. Every voice here is a stock
Kokoro voice (or a blend of two stock style vectors), never a clone of a real person.

Render the audition with the scratch venv (NOT Arwen's):

  ~/.cache/arwen/scratch-tts/venv/bin/python bench/voice_cast.py render
  ~/.cache/arwen/scratch-tts/venv/bin/python bench/voice_cast.py list

Then listen with bench/audition.py.

Engine notes (measured on this machine, 2026-11-27):
- kokoro-onnx 0.4.7 + the v1.0 release model: the library's "newer export" branch feeds
  `speed` as int32 but the model declares float — load_kokoro() shims dtypes at session
  level so every input matches whatever the graph actually declared.
- `speed < 1.0` crashes the model's decoder (negative-size Expand inside /Loop) on any
  onnxruntime we tried (1.24.1–1.32.0). So synthesis always runs at speed 1.0 and pace is
  applied afterwards as a pitch-preserving `ffmpeg atempo` pass. That also keeps voices
  from getting a chipmunk tint when slowed.
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from voice import VOICES  # the cast — single source of truth in voice.py

SCRATCH = Path.home() / ".cache" / "arwen" / "scratch-tts"
MODELS = SCRATCH / "models"
SAMPLES = SCRATCH / "samples" / "audition"
PICK = Path.home() / ".config" / "arwen" / "voice.json"

# The five audition lines, shared with bench/measure_tts.py.
from bench.measure_tts import LINES  # noqa: E402  (path import)

US = "en-us"
GB = "en-gb"

# Ordered cast rows for the audition renderer: (id, persona, spec, speed, lang).
CAST = [(vid, v["persona"], v["spec"], v["speed"], v["lang"]) for vid, v in VOICES.items()]


def load_kokoro():
    from voice import KokoroEngine

    return KokoroEngine(models_dir=MODELS)


def style_for(tts, spec):
    """A voice spec: a name, or (name_a, name_b, weight_a) for a blend of two styles."""
    return tts.style(spec)


def pace(in_wav: Path, out_wav: Path, speed: float) -> None:
    """Pitch-preserving tempo change; speed < 1.0 = slower and warmer."""
    if abs(speed - 1.0) < 1e-3:
        out_wav.write_bytes(in_wav.read_bytes())
        return
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(in_wav),
         "-filter:a", f"atempo={speed}", str(out_wav)],
        check=True,
    )


def render(only=None) -> None:
    tts = load_kokoro()
    import soundfile as sf

    SAMPLES.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for vid, persona, spec, speed, lang in CAST:
        if only and vid not in only:
            continue
        style = style_for(tts, spec)
        for key, text in LINES.items():
            audio, sr = tts.synthesize(text, style, lang)   # engine synth, always speed 1.0
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp_path = Path(tmp.name)
            sf.write(str(tmp_path), audio, sr)
            pace(tmp_path, SAMPLES / f"{vid}_{key}.wav", speed)
            tmp_path.unlink()
        manifest[vid] = {"persona": persona, "speed": speed, "lang": lang}
        print(f"rendered {vid}")
    (SAMPLES / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"manifest -> {SAMPLES / 'manifest.json'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["render", "list"], nargs="?", default="list")
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()
    if args.cmd == "list":
        for vid, persona, _spec, speed, lang in CAST:
            print(f"{vid:9s} speed={speed:<4} {lang}  {persona}")
    else:
        render(set(args.only) if args.only else None)


if __name__ == "__main__":
    main()
