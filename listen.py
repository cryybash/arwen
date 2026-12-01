"""Voice for Arwen — spoken input (the ears).

Pipeline position:  mic → capture (16 kHz mono) → Silero VAD endpointing →
Parakeet STT → transcript fixer → injected as typed input.

Design points, per ROADMAP §10:
- Local-only: Silero VAD + Parakeet TDT 0.6B v3 (int8) on CPU via onnxruntime.
  No network at runtime; nothing is recorded to disk unless ARWEN_VOICE_DEBUG.
- Push-to-talk is the default input mode: a toggle key (F9) starts/stops capture;
  endpointing auto-closes an utterance after a tunable silence (default 900 ms).
- The ears never block the REPL: capture runs on a daemon thread, transcription
  happens on stop, the corrected transcript is injected like typed text.
- The transcript fixer fuzzy-matches against a glossary (repo files + user memory)
  so "agent dot pie" becomes `agent.py`. The corrected transcript is what Arwen sees.
- `fix_transcript` and the VAD/endpoint logic are pure and unit-tested; the STT
  engine loads lazily (it weighs ~600 MB and 19 s cold).

Dependencies (justified in ARWEN.md): onnx-asr (Parakeet + Silero loading) and
soundfile (wav read in tests/tools). Capture uses system `arecord`.
"""

import difflib
import os
import re
import select
import shutil
import subprocess
import threading
import time
import wave as wavmod
from pathlib import Path

import numpy as np

DEFAULT_MODELS_DIR = Path(os.environ.get("ARWEN_TTS_MODELS",
                                         Path.home() / ".cache" / "arwen" / "models"))
SAMPLE_RATE = 16000
FRAME = 512                                   # silero wants exactly 512-sample windows @16k
FRAME_S = FRAME / SAMPLE_RATE                 # 32 ms


def _dbg(msg: str) -> None:
    if os.environ.get("ARWEN_VOICE_DEBUG"):
        print(f"[ears:dbg] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Capture sources — frame iterators of int16 PCM @16 kHz mono
# ---------------------------------------------------------------------------

class MicError(RuntimeError):
    """The capture device could not be opened or died mid-stream."""


def _mic_hint(err: str) -> str:
    if "busy" in err.lower():
        return (f"{err} — another app has the mic (Discord? a browser call?). "
                "Arwen retries on her own once it's free.")
    return err


# Wake-word spellings Parakeet actually produces for a spoken "Arwen"
# (measured: TTS "Arwen." → Arwind / Arwin / Arwent across four voices).
# An explicit list, not a fuzzy ratio: a ratio loose enough to catch
# "arwind" also catches "aren" (as in "aren't") and "warren".
WAKE_ALIASES: dict[str, set[str]] = {
    "arwen": {"arwen", "arwin", "arwind", "arwent", "arwyn", "arwynn", "arween",
              "erwen", "erwin", "irwin", "orwin", "arwens", "arwen's",
              # onset clipped by VAD latency (measured on the user's own voice:
              # "Rwin, what time is it?", "Rwand, what time is it?")
              "rwin", "rwen", "rwand", "rwyn", "arwand", "arwan"},
}


def is_wake_word(token: str, wake_words: list[str]) -> bool:
    tok = token.lower().strip(".,!?'\"")
    return any(tok == w or tok in WAKE_ALIASES.get(w, ()) for w in wake_words)


class ArecordSource:
    """Live mic via system arecord. Nothing touches disk."""

    # When the pinned pcm is busy (an app holds the mic through PipeWire) or
    # gone (unplugged, re-enumerated), the shared PipeWire route still works:
    # PipeWire mixes capture for every client, raw ALSA is one-at-a-time.
    FALLBACK = "pipewire"
    _SWITCH = ("busy", "no such", "cannot find card", "unknown pcm", "not found")

    def __init__(self, device: str | None = None, fallback: str | None = FALLBACK):
        self.device = device
        self.fallback = fallback if device and fallback != device else None
        self.using: str | None = None        # the pcm actually delivering audio

    FALLBACK_WAIT_S = 1.5

    def _open(self, device: str | None, wait_s: float | None = None):
        """Start arecord; return (proc, first chunk). With wait_s, a route that
        opens but never delivers (PipeWire while another process holds the raw
        device exclusively) counts as failed instead of blocking forever."""
        cmd = ["arecord", "-q", "-f", "S16_LE", "-r", str(SAMPLE_RATE), "-c", "1", "-t", "raw"]
        if device:
            cmd[1:1] = ["-D", device]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if wait_s is not None and not select.select([proc.stdout], [], [], wait_s)[0]:
            return proc, b""
        return proc, proc.stdout.read(FRAME * 2)

    @staticmethod
    def _close(proc) -> None:
        proc.terminate()
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            proc.kill()
        proc.stdout.close()
        proc.stderr.close()

    def frames(self):
        proc, first = self._open(self.device)
        if not first and self.fallback:
            proc.wait(timeout=2)
            err = (proc.stderr.read() or b"").decode(errors="replace").lower()
            if any(k in err for k in self._SWITCH):
                why = err.strip().splitlines()[-1] if err.strip() else "unavailable"
                _dbg(f"{self.device}: {why} — trying {self.fallback}")
                self._close(proc)
                proc, first = self._open(self.fallback, wait_s=self.FALLBACK_WAIT_S)
                if not first:                   # the fallback is just as stuck
                    self._close(proc)
                    raise MicError(_mic_hint(why))
                self.using = self.fallback
        if self.using is None:
            self.using = self.device or "default"
        try:
            chunk = first
            while chunk:
                yield np.frombuffer(chunk, dtype="<i2")
                chunk = proc.stdout.read(FRAME * 2)
            # stdout closed on its own: arecord died. Say why instead of
            # ending silently (e.g. "Device or resource busy" when another
            # app — Discord, a browser call — holds the mic through PipeWire).
            if proc.wait(timeout=2) not in (0, None):
                err = (proc.stderr.read() or b"").decode(errors="replace").strip()
                raise MicError(_mic_hint(err.splitlines()[-1] if err else
                                         f"arecord exited {proc.returncode}"))
        finally:
            self._close(proc)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FileSource:
    """A wav file as the mic (tests, /listen debug replays)."""

    finite = True

    def __init__(self, path):
        self.path = str(path)

    def frames(self):
        with wavmod.open(self.path, "rb") as w:
            sr, nch, sw = w.getframerate(), w.getnchannels(), w.getsampwidth()
            if sr != SAMPLE_RATE:
                raise ValueError(f"{self.path}: expected {SAMPLE_RATE} Hz, got {sr}")
            while True:
                chunk = w.readframes(FRAME)
                if not chunk:
                    break
                if nch > 1:
                    data = np.frombuffer(chunk, dtype="<i2").reshape(-1, nch).mean(axis=1)
                    yield data.astype("<i2")
                else:
                    yield np.frombuffer(chunk, dtype="<i2")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


# ---------------------------------------------------------------------------
# Silero VAD — streaming speech probability, stateful
# ---------------------------------------------------------------------------

class SileroVadStream:
    """Stateful streaming VAD: feed 512-sample windows, get speech probabilities.
    Drives the silero ONNX directly (onnx_asr only exposes the offline batch API)."""

    def __init__(self, models_dir: Path | None = None):
        import onnxruntime as ort

        path = (models_dir or DEFAULT_MODELS_DIR) / "silero_vad.onnx"
        self.sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        # Context starts EMPTY, like the official silero-v5 wrapper: a 64-zero
        # prefix poisons the LSTM state so real speech tops out ~3x lower
        # (measured: 0.106 vs 0.305 max prob on the same audio).
        self._context = np.zeros(0, dtype=np.float32)
        self._tail = np.zeros(0, dtype=np.float32)

    def window(self, samples: np.ndarray) -> float:
        """One 512-sample window -> speech probability. Keeps the 64-sample
        context the graph expects between windows."""
        x = np.concatenate([self._context, samples.astype(np.float32)])
        out, state = self.sess.run(None, {
            "input": x[None, :], "state": self._state,
            "sr": np.array(SAMPLE_RATE, dtype=np.int64),
        })
        self._state = state
        self._context = x[-64:].copy()
        return float(out[0, 0])


class Endpoint:
    """Turns a probability stream into utterances. Emits a segment (as one PCM
    array) after `silence_ms` of quiet, keeping pre-roll so word onsets survive."""

    def __init__(self, silence_ms: int = 900, start_thresh: float = 0.5,
                 end_thresh: float = 0.35, preroll_ms: int = 500,
                 max_utterance_ms: int = 30_000):
        self.silence_ms = silence_ms
        self.start_thresh = start_thresh
        self.end_thresh = end_thresh
        self.preroll_frames = int(preroll_ms / 1000 / FRAME_S)
        self.max_windows = int(max_utterance_ms / 1000 / FRAME_S)
        self.reset()

    def reset(self) -> None:
        self.in_speech = False
        self.silence_windows = 0
        self.buffer: list[np.ndarray] = []     # recent windows (preroll ring)
        self.utterance: list[np.ndarray] = []  # windows since speech onset

    def feed(self, window: np.ndarray, prob: float) -> np.ndarray | None:
        """Returns the finished utterance as float32 [-1..1] PCM, or None."""
        if not self.in_speech and prob >= self.start_thresh:
            self.in_speech = True
            self.silence_windows = 0
            self.utterance = list(self.buffer)          # pre-roll included
        if self.in_speech:
            self.utterance.append(window)
            if prob < self.end_thresh:
                self.silence_windows += 1
            else:
                self.silence_windows = 0
            if (self.silence_windows * FRAME_S * 1000 >= self.silence_ms
                    or len(self.utterance) >= self.max_windows):
                out = np.concatenate(self.utterance)
                self.reset()
                return out
        else:
            self.buffer.append(window)
            keep = max(1, self.preroll_frames)
            if len(self.buffer) > keep:
                del self.buffer[:-keep]
        return None


# ---------------------------------------------------------------------------
# STT — Parakeet, lazy
# ---------------------------------------------------------------------------

class Transcriber:
    """Parakeet TDT 0.6B v3 (int8) on CPU. First call loads ~19 s, then RTF ~0.1."""

    def __init__(self, model_name: str = "nemo-parakeet-tdt-0.6b-v3"):
        self.model_name = model_name
        self._model = None

    def _load(self):
        if self._model is None:
            import onnx_asr

            t0 = time.monotonic()
            self._model = onnx_asr.load_model(self.model_name, quantization="int8")
            _dbg(f"parakeet loaded in {time.monotonic()-t0:.1f}s")
        return self._model

    def transcribe(self, pcm_f32: np.ndarray, sr: int = SAMPLE_RATE) -> str:
        model = self._load()
        t0 = time.monotonic()
        if sr != SAMPLE_RATE:
            pcm_f32 = _resample(pcm_f32, sr, SAMPLE_RATE)
        text = str(model.recognize(pcm_f32.astype(np.float32), sample_rate=SAMPLE_RATE) or "").strip()
        _dbg(f"transcribed {len(pcm_f32)/SAMPLE_RATE:.1f}s in {time.monotonic()-t0:.2f}s")
        return text


def _resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return x
    dur = len(x) / sr_in
    n_out = max(1, int(dur * sr_out))
    idx = np.linspace(0, len(x) - 1, n_out)
    return np.interp(idx, np.arange(len(x)), x).astype(np.float32)


def pcm_to_f32(frames: list[np.ndarray]) -> np.ndarray:
    pcm = np.concatenate(frames).astype(np.float32) / 32768.0
    return np.clip(pcm, -1.0, 1.0)


# ---------------------------------------------------------------------------
# Transcript fixer
# ---------------------------------------------------------------------------

_SPOKEN = [
    (re.compile(r"\b(dot|period|point)\b", re.I), "."),
    (re.compile(r"\b(slash|forward slash)\b", re.I), "/"),
    (re.compile(r"\bunderscore\b", re.I), "_"),
    (re.compile(r"\bdash\b|\bhyphen\b", re.I), "-"),
    (re.compile(r"\bcolou?n\b", re.I), ":"),
    (re.compile(r"\bpie\b", re.I), "py"),
]


def _reconstruct(text: str, entries: list[str]) -> str:
    """Join broken-up spoken paths ('agent . py') back into a glossary entry."""
    def repl(m):
        cand = f"{m.group(1)}{m.group(2)}{m.group(3)}"
        for entry in entries:
            if entry.lower() == cand.lower():
                return entry
        return m.group(0)
    return re.sub(r"(\w+)\s*([./_])\s*(\w+)", repl, text)


def fix_transcript(text: str, glossary: list[str], threshold: float = 0.8) -> str:
    """Fuzzy-correct a transcript against a glossary of identifiers, file names
    and jargon from the repo and user memory. 'agent dot pie' -> agent.py.
    Stems only become their full file name when the transcript names the
    extension too — bare prose words are left as words."""
    if not text.strip() or not glossary:
        return text
    low = text.lower()
    for pat, repl in _SPOKEN:
        low = pat.sub(repl, low)
    tokens = re.findall(r"[a-z0-9_./-]+|\w+", low)
    entries = sorted(set(glossary), key=len, reverse=True)
    stems: dict[str, str] = {}
    for e in entries:
        st = Path(e).stem.lower()
        if st and st not in stems:
            stems[st] = e

    def best(tok: str):
        best_e, best_r, best_kind = None, 0.0, "full"
        for e in entries:
            r = difflib.SequenceMatcher(None, tok, e.lower()).ratio()
            if r > best_r:
                best_e, best_r, best_kind = e, r, "full"
        for st, e in stems.items():
            r = difflib.SequenceMatcher(None, tok, st).ratio()
            if r > best_r:
                best_e, best_r, best_kind = st, r, ("stem", e)
        return best_e, best_r, best_kind

    out: list[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        m, r, kind = best(tok)
        if r >= threshold and m is not None:
            if isinstance(kind, tuple):                      # stem hit
                nxt = tokens[i + 1:i + 3]
                full = kind[1]
                if (len(nxt) == 2 and nxt[0] == "."
                        and nxt[1] == Path(full).suffix.lstrip(".").lower()
                        and Path(full).suffix):
                    out.append(full)                          # 'konfig . py' -> config.py
                    i += 3
                    continue
                out.append(m)                                 # bare word: keep the word
                i += 1
                continue
            out.append(m)                                     # full-entry hit
            i += 1
            continue
        out.append(tok)
        i += 1
    result = _reconstruct(" ".join(out), entries)
    if text[:1].isupper() and result:
        result = result[0].upper() + result[1:]
    return result


def glossary_from_files(paths: list[str], extra: list[str] | None = None) -> list[str]:
    """Build a correction glossary: file/dir names and user-supplied terms."""
    g = set(extra or [])
    for p in paths:
        name = Path(p).name
        if name and not name.startswith("."):
            g.add(name)
            stem = Path(name).stem
            if stem:
                g.add(stem)
    return sorted(g)


# ---------------------------------------------------------------------------
# Ears — the push-to-talk controller
# ---------------------------------------------------------------------------

class Ears:
    """Voice-activation controller.

    Modes (ROADMAP §10, user's revision):
    - "ptt"  push-to-talk: start() captures until the first utterance closes
             (one_shot) or stop() is pressed; the transcript is returned.
    - "wake" passive listening: the mic stays open, every closed utterance is
             transcribed locally and gated on the wake word ("Arwen"); only
             wake-gated commands are dispatched to on_command. Utterances are
             dropped while a turn is active or Arwen is speaking (no self-trigger).

    Capture runs on a daemon thread; stop() joins and returns the transcript
    (ptt) or just ends the loop (wake). Nothing is written to disk.
    """

    def __init__(self, transcriber=None, glossary: list[str] | None = None,
                 source_factory=None, silence_ms: int = 900, one_shot: bool = False,
                 mode: str = "ptt", wake_words: list[str] | None = None,
                 on_command=None, is_busy=None, on_reject=None, on_mic=None,
                 retry_s: float = 5.0):
        self.transcriber = transcriber          # lazy Transcriber by default
        self.glossary = glossary or []
        self._source_factory = source_factory or ArecordSource
        self.silence_ms = silence_ms
        self.one_shot = one_shot                # stop capture after the first utterance
        self.mode = mode                        # "ptt" | "wake"
        self.wake_words = [w.lower() for w in (wake_words or ["arwen"])]
        self.on_command = on_command            # wake mode: called with the command text
        self.on_reject = on_reject              # wake mode: called when the gate rejects
        self.on_mic = on_mic                    # wake mode: on_mic(err) when capture fails,
                                                # on_mic(None) once it delivers audio
        self.retry_s = retry_s                  # wake mode: reopen the mic this often
        self.arm_next = False                   # next utterance dispatches ungated (once)
        self.is_busy = is_busy                  # callable -> True means drop utterances
        self._listening = False
        self._stop_evt = threading.Event()
        self._done_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._error: str | None = None
        self._status = ""                       # live status for the prompt line
        self._result: str | None = None

    @property
    def listening(self) -> bool:
        return self._listening

    @property
    def status(self) -> str:
        return self._status

    def start(self) -> bool:
        if self._listening:
            return False
        if not shutil.which("arecord"):
            self._error = "arecord not found — install alsa-utils"
            return False
        self._stop_evt.clear()
        self._done_evt.clear()
        self._result = None
        self._error = None
        self._listening = True
        self._status = "listening…"
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return True

    def _run(self) -> None:
        vad = SileroVadStream()
        endpoint = Endpoint(silence_ms=self.silence_ms)
        utterances: list[np.ndarray] = []
        if self.mode == "wake":
            self._run_wake(vad, endpoint)
            return
        try:
            with self._source_factory() as src:
                pending: np.ndarray = np.zeros(0, dtype=np.float32)
                for frame in src.frames():
                    if self._stop_evt.is_set():
                        break
                    pending = np.concatenate([pending, frame.astype(np.float32)])
                    while len(pending) >= FRAME:
                        window = pending[:FRAME]
                        pending = pending[FRAME:]
                        prob = vad.window(window)
                        self._status = "🎙" if prob >= 0.5 else "listening…"
                        utt = endpoint.feed(window, prob)
                        if utt is not None:
                            utterances.append(utt)
                            _dbg(f"utterance #{len(utterances)}: {len(utt)/SAMPLE_RATE:.1f}s")
                            if self.one_shot:
                                break
                # trailing partial utterance on manual stop
                if endpoint.utterance:
                    utterances.append(np.concatenate(endpoint.utterance))
                    endpoint.reset()
        except Exception as e:
            self._error = f"{type(e).__name__}: {e}"
        finally:
            self._listening = False
            self._status = ""
        self._finish(utterances)

    def _run_wake(self, vad, endpoint) -> None:
        """Wake mode: listen until stop(). A mic that won't open or dies
        (another app grabbed it) is retried every retry_s instead of leaving
        Arwen deaf while the prompt claims she's listening."""
        failed: str | None = ""     # "" = not yet known: the first frame reports "up"
        try:
            while not self._stop_evt.is_set():
                try:
                    with self._source_factory() as src:
                        pending = np.zeros(0, dtype=np.float32)
                        for frame in src.frames():
                            if failed is not None:
                                failed = None
                                if self.on_mic:
                                    self.on_mic(None)
                            if self._stop_evt.is_set():
                                break
                            pending = np.concatenate([pending, frame.astype(np.float32)])
                            while len(pending) >= FRAME:
                                window = pending[:FRAME]
                                pending = pending[FRAME:]
                                prob = vad.window(window)
                                self._status = "🎙" if prob >= 0.5 else "listening…"
                                utt = endpoint.feed(window, prob)
                                if utt is not None:
                                    self._handle_wake(utt)
                                    endpoint.reset()
                        if self._stop_evt.is_set() or getattr(src, "finite", False):
                            break           # a file source ending is just the end
                        err = "the mic stream ended"
                except MicError as e:
                    err = str(e)
                if not failed:              # once per outage, not every retry
                    failed = err
                    _dbg(f"capture failed: {err}")
                    if self.on_mic:
                        self.on_mic(err)
                self._status = "mic unavailable"
                vad.reset()
                endpoint.reset()
                self._stop_evt.wait(self.retry_s)
        except Exception as e:
            self._error = f"{type(e).__name__}: {e}"
        finally:
            self._listening = False
            self._status = ""
            self._done_evt.set()

    def _handle_wake(self, utt: np.ndarray) -> None:
        """Wake gate: transcribe locally, require the wake word, dispatch the rest.
        arm_next short-circuits the gate: the next utterance dispatches as-is
        (her 'what do you need?' follow-up), once."""
        try:
            if self.is_busy and self.is_busy():
                _dbg("busy — utterance dropped")
                return
            if self.transcriber is None:
                self.transcriber = Transcriber()
            text = self.transcriber.transcribe(pcm_to_f32([utt]))
            text = fix_transcript(text, self.glossary)
            _dbg(f"wake candidate: {text!r}")
            if self.arm_next:
                self.arm_next = False
                if self.on_command:
                    self.on_command(text)
                return
            words = re.findall(r"\w+", text.lower())
            for i, w in enumerate(words[:3]):
                if is_wake_word(w, self.wake_words):
                    rest = " ".join(words[i + 1:])
                    if self.on_command:
                        self.on_command(rest)
                    return
            _dbg("no wake word — ignored")
            if self.on_reject:
                self.on_reject(text)
        except Exception as e:
            _dbg(f"wake handling error: {type(e).__name__}: {e}")

    def _finish(self, utterances: list[np.ndarray]) -> None:
        try:
            if not utterances:
                self._result = ""
                return
            pcm = pcm_to_f32(utterances)
            if self.transcriber is None:
                self.transcriber = Transcriber()
            text = self.transcriber.transcribe(pcm)
            self._result = fix_transcript(text, self.glossary)
        except Exception as e:
            self._error = f"{type(e).__name__}: {e}"
            self._result = None
        finally:
            self._done_evt.set()

    def stop(self, timeout: float = 120.0) -> str | None:
        """End listening. ptt: returns the fixed transcript ('' if nothing said).
        wake: returns None; the loop just ends. Raises on capture errors."""
        if not self._listening and not self._thread:
            return None
        self._stop_evt.set()
        self._thread.join(timeout)
        self._done_evt.wait(timeout)
        self._thread = None
        if self._error:
            raise RuntimeError(f"[ears] {self._error}")
        return self._result

    def wait(self, timeout: float = 120.0) -> str | None:
        """One-shot mode: wait for the utterance to auto-close and transcribe.
        Does not cut the capture short; on timeout, forces a stop."""
        deadline = time.monotonic() + timeout
        while self._thread and self._thread.is_alive() and time.monotonic() < deadline:
            self._done_evt.wait(0.2)
        if self._thread and self._thread.is_alive():
            self._stop_evt.set()
            self._thread.join(timeout=10)
        self._thread = None
        self._done_evt.wait(timeout=10)
        if self._error:
            raise RuntimeError(f"[ears] {self._error}")
        return self._result


def mic_check(seconds: float = 4.0, source_factory=None, transcriber=None,
              on_level=None) -> dict:
    """Record `seconds` from the configured capture path and say what it got:
    which pcm delivered, noise floor vs loudest moment, Silero's peak speech
    probability and (if anything sounded like speech) a local transcript.
    on_level(rms, vad_prob) is called per window for a live meter.
    Nothing is written to disk; the audio is dropped on return."""
    src = (source_factory or ArecordSource)()
    vad = SileroVadStream()
    got: list[np.ndarray] = []
    rms: list[float] = []
    vad_max = 0.0
    error = None
    need = int(seconds * SAMPLE_RATE)
    try:
        with src:
            pending = np.zeros(0, dtype=np.float32)
            n = 0
            for frame in src.frames():
                pending = np.concatenate([pending, frame.astype(np.float32)])
                while len(pending) >= FRAME:
                    w, pending = pending[:FRAME], pending[FRAME:]
                    got.append(w)
                    p = vad.window(w)
                    vad_max = max(vad_max, p)
                    r = float(np.sqrt(np.mean((w / 32768.0) ** 2)))
                    rms.append(r)
                    n += FRAME
                    if on_level:
                        on_level(r, p)
                if n >= need:
                    break
    except MicError as e:
        error = str(e)
    out = {"device": getattr(src, "using", None) or getattr(src, "device", None) or "default",
           "error": error, "floor": 0.0, "peak": 0.0, "vad_max": round(vad_max, 3),
           "text": "", "verdict": ""}
    if not got:
        out["verdict"] = f"no audio at all — {error or 'the mic delivered nothing'}"
        return out
    arr = np.array(rms)
    out["floor"] = round(float(np.percentile(arr, 20)), 4)
    out["peak"] = round(float(arr.max()), 4)
    if vad_max >= 0.5:
        if transcriber is None:
            transcriber = Transcriber()
        out["text"] = transcriber.transcribe(pcm_to_f32(got))
        out["verdict"] = "heard speech" if out["text"] else "speech-like sound, but no words came out"
    elif out["peak"] < out["floor"] * 2.5:
        out["verdict"] = ("flat noise only — the mic is muted, the boom is up, "
                          "or this is the wrong mic")
    else:
        out["verdict"] = "sound, but nothing that looked like speech — get closer or speak up"
    return out
