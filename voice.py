"""Voice for Arwen — spoken output (slice 1 of the voice pipeline).

Pipeline position:  Arwen reply → spoken-form rewriter → sentence chunker → TTS → speakers.
(The input side — mic → VAD → STT → fixer — is a later slice.)

Design points, per ROADMAP §10:
- Local-only: Kokoro-82M ONNX on CPU, no network, nothing recorded to disk.
- Audio never blocks the REPL: synthesis + playback run on a daemon worker thread fed
  by a queue. Barge-in (`stop()`) drops pending sentences and kills the player.
- Synthesis starts at the first complete sentence; each sentence is spoken as it is
  synthesised, targeting < 1.5 s from turn end to first audio.
- Spoken-form rewriter: never read code, diffs, tracebacks, long paths, tables or URLs
  aloud — say "the diff's on screen" instead. Full detail stays on screen.
- Voice config: ~/.config/arwen/voice.json (0600), written by bench/audition.py and by
  `/voice <name>`. Override the path with ARWEN_VOICE_FILE (tests do).
- Engine gotchas are shimmed here once (see ROADMAP/DEVELOPMENT): kokoro-onnx 0.4.7 feeds
  `speed` int32 where the v1.0 model declares float (session-level dtype shim), and
  speed < 1.0 crashes the model's decoder — synthesis always runs at 1.0 and pace is a
  pitch-preserving `ffmpeg atempo` pass in the player chain.
- Expression (slice 3): the speech director tags every sentence with one of 7 emotions;
  Kokoro gets pacing-only emotion (KOKORO_PACE + inter-sentence PAUSE_AFTER silence in
  the player stream); the studio tier, Chatterbox-Turbo on CUDA behind the same engine
  interface, gets real emotion (CHATTERBOX_EMOTION → exaggeration/cfg_weight) and falls
  back to Kokoro automatically when the GPU budget says no (gpu.py).

New dependency (justified in ARWEN.md): kokoro-onnx (plus its misaki/espeak phonemizer),
the local voice engine. Playback and pace use the system binaries (aplay/paplay/ffmpeg).
"""

import copy
import json
import os
import queue
import re
import shutil
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Voice config
# ---------------------------------------------------------------------------

DEFAULT_MODELS_DIR = Path.home() / ".cache" / "arwen" / "models"
DEFAULT_STUDIO_PYTHON = Path.home() / ".cache" / "arwen" / "scratch-tts" / "venv" / "bin" / "python"
SAMPLE_RATE = 24000

# The cast — single source of truth. bench/voice_cast.py imports this.
# spec: a stock voice name, or (name_a, name_b, weight_a) to blend two style vectors.
# speed < 1.0 is pace (slower = warmer), applied by the player, never by the model.
VOICES: dict[str, dict] = {
    "friday":   {"persona": "FRIDAY-spirit: crisp, warm, steady, no theatrics", "spec": "af_sarah",    "speed": 1.00, "lang": "en-us"},
    "heart":    {"persona": "warm, expressive, the Kokoro default",             "spec": "af_heart",    "speed": 1.00, "lang": "en-us"},
    "velvet":   {"persona": "sultry, unhurried",                                "spec": "af_bella",    "speed": 0.90, "lang": "en-us"},
    "scarlet":  {"persona": "passionate, full pace",                            "spec": "af_bella",    "speed": 1.00, "lang": "en-us"},
    "whisper":  {"persona": "breathy, close-mic intimacy",                      "spec": "af_nicole",   "speed": 0.88, "lang": "en-us"},
    "silk":     {"persona": "smooth, low and calm",                             "spec": "af_kore",     "speed": 0.92, "lang": "en-us"},
    "sky":      {"persona": "bright, playful, younger",                         "spec": "af_sky",      "speed": 1.00, "lang": "en-us"},
    "posh":     {"persona": "British, refined, composed",                       "spec": "bf_emma",     "speed": 0.95, "lang": "en-gb"},
    "isabella": {"persona": "British, soft and breathy",                        "spec": "bf_isabella", "speed": 0.90, "lang": "en-gb"},
    "lily":     {"persona": "British, light and clear",                         "spec": "bf_lily",     "speed": 0.95, "lang": "en-gb"},
    "heartvel": {"persona": "blend: heart warm base with bella's colour",       "spec": ("af_heart", "af_bella", 0.6),  "speed": 0.95, "lang": "en-us"},
    "silkvel":  {"persona": "blend: silk with a whisper of bella",              "spec": ("af_kore", "af_bella", 0.75),  "speed": 0.92, "lang": "en-us"},
}

DEFAULT_CONFIG = {
    "engine": "kokoro-82M",
    "default": "heart",           # the user's pick (audition round 1)
    "favorites": ["heart", "lily"],
    "enabled": False,             # voice is opt-in; /voice on to start
    "voices": {},                 # id -> overrides {persona, spec, speed, lang}
}


def voice_file() -> Path:
    return Path(os.environ.get("ARWEN_VOICE_FILE", Path.home() / ".config/arwen/voice.json"))


def load_config() -> dict:
    path = voice_file()
    cfg = copy.deepcopy(DEFAULT_CONFIG)   # deep: callers mutate nested dicts (voices)
    if path.exists():
        try:
            cfg.update(copy.deepcopy(json.loads(path.read_text())))
        except (json.JSONDecodeError, OSError):
            pass  # a broken config falls back to defaults; save repairs it
    return cfg


def save_config(cfg: dict) -> Path:
    path = voice_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(cfg, indent=2))
    os.chmod(tmp, 0o600)
    os.chmod(path.parent, 0o700)
    tmp.replace(path)
    return path


def voice_spec(cfg: dict, vid: str) -> dict:
    """The full spec for a voice id: cast entry overlaid with user overrides."""
    base = dict(VOICES.get(vid) or cfg.get("voices", {}).get(vid) or {})
    base.update({k: v for k, v in (cfg.get("voices", {}).get(vid) or {}).items()})
    base.setdefault("spec", vid)
    base.setdefault("speed", 1.0)
    base.setdefault("lang", "en-us")
    return base


def set_default(vid: str, cfg: dict | None = None) -> dict:
    """Switch the default voice (persisting it) and return the new config."""
    if vid not in VOICES:
        raise KeyError(f"unknown voice '{vid}'")
    cfg = cfg if cfg is not None else load_config()
    cfg["default"] = vid
    if vid not in cfg.get("favorites", []):
        cfg.setdefault("favorites", []).append(vid)
    cfg.setdefault("voices", {}).setdefault(vid, {})
    save_config(cfg)
    return cfg


# ---------------------------------------------------------------------------
# Spoken-form rewriter
# ---------------------------------------------------------------------------

_PATH_RE = re.compile(
    r"(?:[\w.-]+/)+[\w.-]+|[\w.-]+\.(?:py|pyi|md|json|jsonl|ts|tsx|js|jsx|txt|sh|bash|"
    r"toml|yaml|yml|log|csv|cfg|ini|rs|go|c|h|cpp|html|css|sql|lock)\b")
_URL_RE = re.compile(r"https?://\S+")
_EMOJI_RE = re.compile(r"[\U0001F000-\U0001FAFF\u2190-\u21FF\u2500-\u27BF\uFE0F]")


def _drop_block(lines: list[str], marker: str) -> None:
    """Replace a contiguous block of interesting-but-unspoken lines with a note."""
    if lines and not any(l.strip() == marker for l in lines[-3:]):
        lines.append("")
        lines.append(marker)


def spoken_form(text: str, max_sentences: int | None = None) -> str:
    """Rewrite a reply into something safe and natural to speak. Rules-first —
    the screen keeps the full detail; speech only ever loses, never invents.
    She reads the whole reply by default (user's call); pass max_sentences to cap."""
    if not text or not text.strip():
        return ""

    out: list[str] = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        s = line.strip()

        if s.startswith("```"):                       # fenced code block
            _drop_block(out, "The code is on screen.")
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                i += 1
            i += 1
            continue

        if s.startswith("Traceback"):                 # python traceback
            _drop_block(out, "The traceback is on screen.")
            while i + 1 < len(lines) and (lines[i + 1].startswith(("  ", "\t"))
                                          or "File \"" in lines[i + 1]
                                          or re.match(r"\S+Error", lines[i + 1])):
                i += 1
            i += 1
            continue

        if s and s.count("|") >= 2:                   # markdown table row
            _drop_block(out, "There's a table on screen.")
            while i < len(lines) and lines[i].strip().count("|") >= 2:
                i += 1
            continue

        if re.match(r"^[-+^]{3,}|^diff --git|^@@", s):  # unified diff header
            _drop_block(out, "The diff is on screen.")
            while i < len(lines) and re.match(r"^[-+^]{3,}|^diff --git|^@@|^[+-]", lines[i]):
                i += 1
            continue

        out.append(line)
        i += 1

    text = "\n".join(out)
    text = _URL_RE.sub("a link on screen", text)
    text = _PATH_RE.sub("the file on screen", text)
    text = re.sub(r"`([^`]*)`", r"\1", text)          # inline code: keep short contents
    text = re.sub(r"(\*\*|__|\*|~~)", "", text)       # markdown emphasis (single _ survives: identifiers)
    text = re.sub(r"^#{1,6}\s*", "", text, flags=re.M)  # headers
    text = re.sub(r"^>\s?", "", text, flags=re.M)       # quotes
    text = re.sub(r"^[\s]*[-*+]\s+", "", text, flags=re.M)  # bullets
    text = _EMOJI_RE.sub("", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text).strip()

    sents = split_sentences(text)
    if max_sentences and len(sents) > max_sentences:
        sents = sents[:max_sentences] + ["The rest is on screen."]
    spoken = " ".join(s.strip() for s in sents if s.strip())

    if not any(ch.isalnum() for ch in spoken):         # nothing speakable survived
        return "The reply is on screen."
    return spoken


_DOT = "\x00DOT\x00"
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_ABBREV = ("e.g", "i.e", "etc", "vs", "Dr", "Mr", "Mrs", "Ms", "Jr", "Sr", "St", "No")


def split_sentences(text: str) -> list[str]:
    """Sentence chunker that survives decimals, versions and abbreviations."""
    text = text.replace("\n", " ")
    for a in _ABBREV:
        text = re.sub(rf"\b{re.escape(a)}\.(?=\s)", f"{a}{_DOT}", text)
    text = re.sub(r"(\d)\.(\d)", rf"\1{_DOT}\2", text)  # 3.14, v1.0
    parts = [p.replace(_DOT, ".") for p in _SENT_SPLIT_RE.split(text) if p.strip()]
    return parts


# ---------------------------------------------------------------------------
# Speech director — per-sentence emotion, so she isn't monotone
# ---------------------------------------------------------------------------

# Cue → emotion. Rules-first (the repo way); an LLM director can replace this later.
_EMOTION_CUES = [
    (re.compile(r"\b(great|perfect|awesome|excellent|nice|love it|works now)\b", re.I), "excited"),
    (re.compile(r"\b(sorry|unfortunately|bad news|failed|failing|broke|broken|wrong|can't)\b", re.I), "sympathetic"),
    (re.compile(r"\b(hmm|let me think|not sure|maybe|perhaps|wondering)\b", re.I), "pondering"),
    (re.compile(r"\b(quick|by the way|btw|heads up|note)\b", re.I), "brisk"),
]


def direct_emotion(sentence: str, default: str = "warm") -> str:
    """Classify one sentence's delivery. '?' → curious beats other weak cues."""
    if sentence.strip().endswith("?"):
        return "curious"
    if sentence.strip().endswith("!"):
        return "excited"
    for pat, emo in _EMOTION_CUES:
        if pat.search(sentence):
            return emo
    return default


# How each emotion maps to engine knobs.
# Kokoro: pace multiplier only (its style vectors are fixed — that's the monotone
# ceiling). Chatterbox: exaggeration + cfg_weight on the GPU.
KOKORO_PACE = {
    "warm": 1.0, "excited": 1.08, "sympathetic": 0.88, "curious": 0.97,
    "pondering": 0.85, "brisk": 1.12, "serious": 0.93,
}
PAUSE_AFTER = {
    "warm": 0.25, "excited": 0.10, "sympathetic": 0.45, "curious": 0.30,
    "pondering": 0.50, "brisk": 0.05, "serious": 0.35,
}
CHATTERBOX_EMOTION = {
    "warm": {"exaggeration": 0.45, "cfg_weight": 0.5},
    "excited": {"exaggeration": 0.70, "cfg_weight": 0.4},
    "sympathetic": {"exaggeration": 0.45, "cfg_weight": 0.7},
    "curious": {"exaggeration": 0.50, "cfg_weight": 0.4},
    "pondering": {"exaggeration": 0.35, "cfg_weight": 0.6},
    "brisk": {"exaggeration": 0.40, "cfg_weight": 0.5},
    "serious": {"exaggeration": 0.30, "cfg_weight": 0.7},
}


def silence(seconds: float, sr: int) -> np.ndarray:
    return np.zeros(int(sr * seconds), dtype=np.float32)


# ---------------------------------------------------------------------------
# Engines (lazy — importing this module must not load a model)
# ---------------------------------------------------------------------------

def shim_chatterbox() -> None:
    """Session-level shim for chatterbox-tts 0.1.7 + torch 2.15 (measured in
    bench/measure_tts.py): norm_loudness multiplies the reference wav by a
    np.float64 gain; numpy NEP 50 promotes the whole wav to float64 and the
    fp32 model then fails downstream (mel matmul, RNN). Cast back to float32
    at that one leak point. Idempotent.""" 
    import numpy as _np
    from chatterbox.tts_turbo import ChatterboxTurboTTS

    if getattr(ChatterboxTurboTTS.norm_loudness, "_arwen_f32", False):
        return
    orig = ChatterboxTurboTTS.norm_loudness

    def norm_loudness_f32(self, wav, sr, target_lufs=-27):
        return _np.asarray(orig(self, wav, sr, target_lufs), dtype=_np.float32)

    norm_loudness_f32._arwen_f32 = True
    ChatterboxTurboTTS.norm_loudness = norm_loudness_f32


class KokoroEngine:
    """Kokoro-82M ONNX with the two release-model shims baked in."""

    def __init__(self, models_dir: Path | None = None):
        models_dir = models_dir or Path(os.environ.get("ARWEN_TTS_MODELS", DEFAULT_MODELS_DIR))
        from kokoro_onnx import Kokoro

        self.tts = Kokoro(str(models_dir / "kokoro-v1.0.onnx"), str(models_dir / "voices-v1.0.bin"))
        self._shim_dtypes()

    def _shim_dtypes(self) -> None:
        orig_run = self.tts.sess.run
        declared = {i.name: i.type for i in self.tts.sess.get_inputs()}

        def run(output_names, input_feed, *args, **kwargs):
            feed = {}
            for name, value in dict(input_feed).items():
                want = declared.get(name, "")
                if want == "tensor(float)":
                    value = np.asarray(value, dtype=np.float32)
                elif want.startswith("tensor(int"):
                    value = np.asarray(value, dtype=np.int64 if "int64" in want else np.int32)
                feed[name] = value
            return orig_run(output_names, feed, *args, **kwargs)

        self.tts.sess.run = run

    def style(self, spec):
        """A voice spec: a stock name, or (name_a, name_b, weight_a) for a blend."""
        if isinstance(spec, str):
            return spec
        name_a, name_b, weight_a = spec
        a = np.asarray(self.tts.get_voice_style(name_a), dtype=np.float32)
        b = np.asarray(self.tts.get_voice_style(name_b), dtype=np.float32)
        return weight_a * a + (1.0 - weight_a) * b

    def synthesize(self, text: str, spec, lang: str = "en-us", emotion: str = "warm") -> tuple[np.ndarray, int]:
        """Always synthesises at model speed 1.0; pace is applied downstream.
        `emotion` is accepted for interface parity but is pacing-only here: the
        Speaker applies KOKORO_PACE in the player chain (the style vectors are
        fixed — that's the monotone ceiling)."""
        audio, sr = self.tts.create(text, voice=self.style(spec), speed=1.0, lang=lang)
        return np.asarray(audio, dtype=np.float32), int(sr)


class ChatterboxEngine:
    """Studio tier: Chatterbox-Turbo on CUDA — where real emotion lives.

    Runs as a persistent worker subprocess under the SCRATCH venv's python:
    torch 2.15 + chatterbox-tts live only there, by design (ARWEN.md — no
    multi-GB deps in Arwen's own venv), so the live REPL speaks through a pipe
    and an import test in this venv can never load the studio path. Raises on
    anything that should push the caller back to Kokoro rather than risk chat:
    no GPU room (budget), missing scratch install, load failure, worker death.
    `ref_wav` is the reference clip (cloned only from clips we render
    ourselves); emotion maps through CHATTERBOX_EMOTION to the generate knobs.
    """

    emotion_pacing = False        # expression lives in the knobs, not atempo
    READY_TIMEOUT = 240.0         # torch import + model load + warmup, cold-cache worst case

    def __init__(self, ref_wav: str | None = None, budget=None,
                 python: str | None = None, script: str | None = None):
        import gpu as gpu_mod

        (budget or gpu_mod.GpuBudget()).require()      # VramError if the card can't afford it
        if not ref_wav:
            raise RuntimeError("studio voices need a reference clip (voices.<id>.ref)")
        self.ref_wav = ref_wav
        self.sr = 0
        py = python or os.environ.get("ARWEN_STUDIO_PYTHON") or str(DEFAULT_STUDIO_PYTHON)
        if not Path(py).exists():
            raise RuntimeError(f"scratch venv python not found: {py} (ARWEN_STUDIO_PYTHON overrides)")
        self._proc = subprocess.Popen(
            [py, script or str(Path(__file__).resolve()), "--chatterbox-worker"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        try:
            self._send({"op": "init", "ref": str(ref_wav)})
            self.sr = self._await_ready()
        except Exception as e:
            self._kill()
            raise RuntimeError(f"studio worker failed to start: {e}") from e

    # -- worker protocol (mirror of chatterbox_worker_main) ------------------

    def _send(self, req: dict) -> None:
        self._proc.stdin.write((json.dumps(req) + "\n").encode())
        self._proc.stdin.flush()

    def _await_ready(self) -> int:
        deadline = time.monotonic() + self.READY_TIMEOUT

        def read():
            while time.monotonic() < deadline:
                line = self._proc.stdout.readline()
                if not line:
                    return                        # EOF: worker died
                if line.startswith(b"READY "):    # skip any stray pre-READY noise
                    ready.append(line.decode().strip())
                    return

        ready: list[str] = []
        t = threading.Thread(target=read, daemon=True)
        t.start()
        t.join(self.READY_TIMEOUT)
        if not ready:
            raise RuntimeError("no READY line from the studio worker")
        return int(ready[0].split()[1])

    @staticmethod
    def _read_exact(stream, n: int) -> bytes | None:
        buf = b""
        while len(buf) < n:
            chunk = stream.read(n - len(buf))
            if not chunk:
                return None
            buf += chunk
        return buf

    def synthesize(self, text: str, spec, lang: str = "en-us", emotion: str = "warm") -> tuple[np.ndarray, int]:
        ref = spec if isinstance(spec, str) and spec.endswith(".wav") else self.ref_wav
        knobs = CHATTERBOX_EMOTION.get(emotion, CHATTERBOX_EMOTION["warm"])
        self._send({"op": "synth", "text": text, "ref": ref,
                    "exaggeration": knobs["exaggeration"], "cfg_weight": knobs["cfg_weight"]})
        header = self._read_exact(self._proc.stdout, 8)
        if header is None or self._proc.poll() is not None:
            raise RuntimeError("studio worker died before responding")
        sr, count = struct.unpack("<II", header)
        raw = self._read_exact(self._proc.stdout, count * 4)
        if raw is None:
            raise RuntimeError("studio worker died mid-frame")
        return np.frombuffer(raw, dtype="<f4"), int(sr)

    def release(self) -> None:
        """Hand the VRAM back so Ollama can reclaim it (voice never holds chat's
        memory): quit the worker — the card frees when the process exits."""
        self._kill()

    def _kill(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            if proc.poll() is None:
                try:
                    proc.stdin.write((json.dumps({"op": "quit"}) + "\n").encode())
                    proc.stdin.flush()
                except (OSError, ValueError):
                    pass
        finally:
            try:
                if proc.stdin:
                    proc.stdin.close()
            except (OSError, ValueError):
                pass
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)


def to_pcm16(audio: np.ndarray) -> bytes:
    return (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


def chatterbox_available() -> bool:
    """Is chatterbox-tts importable in the running venv? (Bench/studio install;
    a voice-less Kokoro-only install stays fully functional without it.)"""
    try:
        import chatterbox  # noqa: F401
        return True
    except ImportError:
        return False


def studio_available() -> bool:
    """Can the studio tier run at all — either importable right here (the bench
    renders under the scratch venv) or through the scratch-venv worker that
    ChatterboxEngine spawns. Arwen's own venv never carries torch."""
    py = os.environ.get("ARWEN_STUDIO_PYTHON") or str(DEFAULT_STUDIO_PYTHON)
    return chatterbox_available() or Path(py).exists()


def chatterbox_worker_main() -> int:
    """Studio worker process — spawned by ChatterboxEngine as
    `<scratch venv python> voice.py --chatterbox-worker`. The GPU budget is NOT
    checked here (the parent refuses before spawning). Stdin: JSON lines
    (init/synth/quit). Stdout: 'READY <sr>\\n', then one binary frame per synth:
    <sr:u32 LE><count:u32 LE><count × f32 samples>."""
    import os

    # Chatterbox and friends print banners ("loaded PerthNet …", tqdm bars,
    # "S3 Token -> Mel Inference…") straight to stdout — which would both break
    # the READY handshake and corrupt binary frames mid-stream. Park the real
    # stdout on a saved fd and point fd 1 at stderr: every stray print lands in
    # the parent's DEVNULL, and the protocol below owns a clean pipe.
    saved = os.dup(1)
    os.dup2(2, 1)
    proto = os.fdopen(saved, "wb", buffering=0)

    shim_chatterbox()
    from chatterbox.tts_turbo import ChatterboxTurboTTS

    init = json.loads(sys.stdin.readline() or "{}")
    tts = ChatterboxTurboTTS.from_pretrained(device="cuda")
    if init.get("ref"):
        tts.generate("Warm up.", audio_prompt_path=str(init["ref"]))
    proto.write(f"READY {int(tts.sr)}\n".encode())
    for line in sys.stdin:
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            continue
        if req.get("op") == "quit":
            return 0
        wav = tts.generate(req["text"], audio_prompt_path=str(req.get("ref") or init.get("ref")),
                           exaggeration=float(req.get("exaggeration", 0.45)),
                           cfg_weight=float(req.get("cfg_weight", 0.5)))
        audio = np.asarray(wav).squeeze().astype("<f4", copy=False)
        proto.write(struct.pack("<II", int(tts.sr), audio.size))
        proto.write(audio.tobytes())
    return 0


if __name__ == "__main__" and "--chatterbox-worker" in sys.argv:
    raise SystemExit(chatterbox_worker_main())


# ---------------------------------------------------------------------------
# Speaker — worker thread + player, never blocks the REPL
# ---------------------------------------------------------------------------

def _dbg(msg: str) -> None:
    """Voice debug trace, env-gated: ARWEN_VOICE_DEBUG=1. Metadata only, never audio
    content — and never written to disk by voice.py itself."""
    if os.environ.get("ARWEN_VOICE_DEBUG"):
        print(f"[voice:dbg] {msg}", flush=True)


def _player_cmd(player: str, sr: int) -> list[str]:
    if player == "paplay":
        return ["paplay", "--raw", "--format=s16le", "--rate", str(sr), "--channels", "1"]
    return ["aplay", "-q", "-f", "S16_LE", "-r", str(sr), "-c", "1", "-t", "raw"]


class Speaker:
    """Queue-fed speech. say() returns immediately; a daemon thread synthesises and
    streams raw PCM into the player. stop() barge-ins; close() shuts down cleanly."""

    def __init__(self, cfg: dict | None = None, engine=None, player_factory=None, player: str | None = None):
        self.cfg = cfg if cfg is not None else load_config()
        self.engine = engine                      # injectable (tests, studio tier)
        self._player_factory = player_factory     # injectable (tests)
        self._player = player or ("paplay" if shutil.which("paplay") else "aplay")
        self._q: queue.Queue = queue.Queue()
        self._proc: subprocess.Popen | None = None
        self._sr = SAMPLE_RATE
        self._lock = threading.Lock()
        self._engine_lock = threading.Lock()
        self._started = False
        self.fallback_reason: str | None = None   # why the studio tier fell back to Kokoro
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    # -- public ------------------------------------------------------------

    @property
    def enabled(self) -> bool:
        return bool(self.cfg.get("enabled"))

    @property
    def speaking(self) -> bool:
        """Anything queued or a player process still alive."""
        if not self._q.empty():
            return True
        proc = self._proc
        return proc is not None and proc.poll() is None

    def say(self, text: str) -> None:
        """Speak a reply: rewriter → sentences, each tagged with an emotion by the
        speech director. Returns immediately."""
        if not self.enabled:
            return
        spoken = spoken_form(text)
        if not spoken:
            return
        self.stop_pending()                       # a new turn supersedes the last
        for s in split_sentences(spoken):
            if s.strip():
                self._q.put(("speak", (s.strip(), direct_emotion(s))))

    def stop(self) -> None:
        """Barge-in: drop everything queued and silence the player now.
        Waits for the player to actually die so callers can rely on silence."""
        self.stop_pending()
        self._q.put(("silence", None))
        self.flush(timeout=5.0)

    def stop_pending(self) -> None:
        while True:
            try:
                self._q.get_nowait()
                self._q.task_done()
            except queue.Empty:
                return

    def prewarm(self) -> None:
        """Start loading the configured engine now, in the background. The
        studio load is ~15-25 s once you count the scratch-venv torch import —
        absorb it at REPL start (/voice on) or at the /voice studio flip
        instead of at the first spoken reply. Idempotent; a failure just
        records the fallback, exactly as the lazy path would."""
        if self.engine is not None or not self.enabled:
            return

        def go():
            with self._engine_lock:
                if self.engine is None:
                    try:
                        self.engine = self._build_engine()
                    except Exception as e:        # never let prewarm take anything down
                        print(f"[voice] engine prewarm failed: {e}", flush=True)

        threading.Thread(target=go, daemon=True).start()

    def flush(self, timeout: float = 10.0) -> bool:
        """Block until everything queued has been spoken (tests, /voice test).
        Returns False if the queue never drained within timeout."""
        deadline = time.monotonic() + timeout
        while self._q.unfinished_tasks > 0:
            if time.monotonic() > deadline:
                return False
            time.sleep(0.01)
        return True

    def close(self) -> None:
        self._q.put(("quit", None))
        self._thread.join(timeout=5)
        with self._lock:
            self._kill_player()
        if self._engine_lock.acquire(timeout=10):        # a prewarm build may be in flight
            try:
                if self.engine is not None and hasattr(self.engine, "release"):
                    self.engine.release()                 # studio tier: hand VRAM back to chat
            finally:
                self._engine_lock.release()

    # -- worker ------------------------------------------------------------

    def _worker(self) -> None:
        while True:
            kind, payload = self._q.get()
            try:
                if kind == "quit":
                    return
                if kind == "silence":
                    with self._lock:
                        self._kill_player()
                elif kind == "speak":
                    self._speak(payload)
            except Exception as e:                # speech must never take the REPL down
                print(f"[voice] {type(e).__name__}: {e}", flush=True)
                import traceback
                traceback.print_exc()
            finally:
                self._q.task_done()

    def _speak(self, item: tuple[str, str]) -> None:
        sentence, emotion = item
        if self.engine is None:
            with self._engine_lock:               # prewarm may be building it already
                if self.engine is None:
                    self.engine = self._build_engine()    # lazy: first spoken sentence loads it
        vid = self.cfg.get("default", "heart")
        spec_v = voice_spec(self.cfg, vid)
        try:
            audio, sr = self.engine.synthesize(sentence, spec_v["spec"],
                                              spec_v.get("lang", "en-us"), emotion=emotion)
        except Exception as e:
            if getattr(self.engine, "emotion_pacing", True):
                raise                            # light engine problems are just reported
            # studio died mid-session (worker crash, GPU hiccup): this sentence
            # still gets spoken — one clean swap to Kokoro, never a reload loop
            self.fallback_reason = f"studio died mid-session: {e}"
            print(f"[voice] studio engine died ({e}); swapping to Kokoro for the rest of "
                  f"the session", flush=True)
            try:
                self.engine.release()
            except Exception:
                pass
            with self._engine_lock:
                self.engine = KokoroEngine()
            audio, sr = self.engine.synthesize(sentence, spec_v["spec"],
                                               spec_v.get("lang", "en-us"), emotion=emotion)
        self._sr = sr
        speed = float(spec_v.get("speed", 1.0) or 1.0)
        if getattr(self.engine, "emotion_pacing", True):   # Kokoro: pacing-only emotion
            speed *= KOKORO_PACE.get(emotion, 1.0)
        pcm = to_pcm16(audio) + to_pcm16(silence(PAUSE_AFTER.get(emotion, 0.25), sr))
        _dbg(f"speak: {len(pcm)} bytes @ {sr} Hz, speed {speed}, voice {vid}, emotion {emotion}")
        with self._lock:
            proc = self._ensure_player(sr, speed)
            _dbg(f"player pid={getattr(proc, 'pid', '?')} poll={proc.poll()}")
            try:
                proc.stdin.write(pcm)
                proc.stdin.flush()
            except (BrokenPipeError, ValueError):
                _dbg("write failed (broken pipe), respawning player")
                self._kill_player()
                proc = self._ensure_player(sr, speed)
                proc.stdin.write(pcm)
                proc.stdin.flush()
            _dbg(f"written; player poll={proc.poll()}")

    def _build_engine(self):
        """Config picks the engine; the studio tier falls back to Kokoro rather
        than ever breaking chat (no GPU room, missing install, load failure)."""
        name = self.cfg.get("engine", "kokoro-82M")
        if name == "chatterbox-turbo":
            try:
                spec_v = voice_spec(self.cfg, self.cfg.get("default", "heart"))
                return ChatterboxEngine(ref_wav=spec_v.get("ref"))
            except Exception as e:
                self.fallback_reason = f"{name}: {e}"
                _dbg(f"studio engine unavailable → Kokoro: {e}")
                print(f"[voice] studio engine unavailable ({e}); "
                      f"falling back to Kokoro (pacing-only emotion)", flush=True)
        return KokoroEngine()

    def _ensure_player(self, sr: int, speed: float) -> subprocess.Popen:
        if self._proc is not None and self._proc.poll() is None and self._sr == sr:
            return self._proc
        self._kill_player()
        popen = self._player_factory or subprocess.Popen
        sink = popen(_player_cmd(self._player, sr), stdin=subprocess.PIPE,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if abs(speed - 1.0) >= 1e-3:
            pace = popen(
                ["ffmpeg", "-v", "error", "-f", "s16le", "-ar", str(sr), "-ac", "1", "-i", "pipe:0",
                 "-filter:a", f"atempo={speed}", "-f", "s16le", "-ar", str(sr), "-ac", "1", "pipe:1"],
                stdin=subprocess.PIPE, stdout=sink.stdin, stderr=subprocess.DEVNULL)
            self._proc = pace
            self._pace = pace
        else:
            self._proc = sink
            self._pace = None
        self._sr = sr
        return self._proc

    def _kill_player(self) -> None:
        for proc in (getattr(self, "_pace", None), self._proc):
            if proc is not None and proc.poll() is None:
                try:
                    proc.stdin.close()
                except (OSError, ValueError):
                    pass
                proc.terminate()
            if proc is not None:
                try:                    # reap: no zombie paplays lingering in pgrep
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2)
        self._pace = None
        self._proc = None

    def _start_player(self, sr: int, speed: float):  # kept for clarity/tests
        return self._ensure_player(sr, speed)
