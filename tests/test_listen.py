"""Tests for listen.py — the ears. Pure-logic tests run everywhere; the live
VAD+STT integration test runs only when the models are on disk (and uses a
Kokoro-generated sample, so no real recording is involved)."""

import os
import tempfile
import unittest
from unittest import mock
import wave as wavmod
from pathlib import Path

import numpy as np

import listen

MODELS = Path.home() / ".cache" / "arwen" / "models"
SAMPLES = Path.home() / ".cache" / "arwen" / "scratch-tts" / "samples" / "audition"


def _windows(n, seed=0):
    rng = np.random.default_rng(seed)
    return [rng.integers(-300, 300, listen.FRAME).astype("<i2") for _ in range(n)]


class Endpoint(unittest.TestCase):
    def setUp(self):
        self.ep = listen.Endpoint(silence_ms=900)
        self.vad = listen.SileroVadStream() if (MODELS / "silero_vad.onnx").exists() else None

    def test_no_utterance_without_speech(self):
        for w in _windows(50):
            self.assertIsNone(self.ep.feed(w, 0.05))

    def test_emits_after_silence(self):
        out = None
        frames = 0
        for w in _windows(100):
            prob = 0.9 if frames < 30 else 0.1   # 30 windows speech, then quiet
            out = self.ep.feed(w, prob)
            frames += 1
            if out is not None:
                break
        self.assertIsNotNone(out)
        # ~30 speech windows + 900ms of silence windows + preroll
        self.assertGreater(len(out), 30 * listen.FRAME)
        self.assertLess(len(out) / listen.SAMPLE_RATE, 4.0)

    def test_preroll_keeps_word_onsets(self):
        # speech starts after 10 quiet windows: pre-roll should prepend ~300ms of audio
        ep = listen.Endpoint(silence_ms=900)
        out = None
        for i, w in enumerate(_windows(60)):
            out = ep.feed(w, 0.9 if 10 <= i < 20 else 0.1)
            if out is not None:
                break
        self.assertIsNotNone(out)
        self.assertGreaterEqual(len(out) / listen.SAMPLE_RATE, 0.25)  # preroll present

    def test_reset_between_utterances(self):
        self.test_emits_after_silence()
        self.assertEqual(self.ep.in_speech, False)
        self.assertEqual(self.ep.utterance, [])


class SileroVad(unittest.TestCase):
    def setUp(self):
        if not (MODELS / "silero_vad.onnx").exists():
            self.skipTest("silero_vad.onnx not downloaded")

    def test_windows_are_probabilities(self):
        vad = listen.SileroVadStream()
        rng = np.random.default_rng(1)
        for _ in range(5):
            w = rng.integers(-2000, 2000, listen.FRAME).astype("<i2")
            p = vad.window(w)
            self.assertGreaterEqual(p, 0.0)
            self.assertLessEqual(p, 1.0)

    def test_reset_clears_state(self):
        vad = listen.SileroVadStream()
        w = np.zeros(listen.FRAME, dtype="<i2")
        vad.window(w)
        vad.reset()
        self.assertTrue(np.all(vad._state == 0))
        self.assertTrue(np.all(vad._context == 0))


class Fixer(unittest.TestCase):
    def test_spoken_punctuation(self):
        g = ["agent.py", "voice.py"]
        self.assertEqual(listen.fix_transcript("agent dot pie", g), "agent.py")

    def test_fuzzy_file_match(self):
        g = ["config.py", "voice.py", "arwen.py"]
        out = listen.fix_transcript("open the konfig dot pie file", g)
        self.assertIn("config.py", out)
        self.assertNotIn("konfig", out)

    def test_unknown_words_untouched(self):
        g = ["voice.py"]
        out = listen.fix_transcript("please refactor the auth module", g)
        self.assertEqual(out, "please refactor the auth module")

    def test_case_preserved(self):
        g = ["JWT"]
        out = listen.fix_transcript("the jay double you tee expired", g)  # no fuzzy hit
        self.assertEqual(out, "the jay double you tee expired")

    def test_glossary_from_files(self):
        g = listen.glossary_from_files(["src/agent.py", "voice.py"], extra=["JWT"])
        self.assertIn("agent.py", g)
        self.assertIn("agent", g)          # stem too
        self.assertIn("JWT", g)


class Resample(unittest.TestCase):
    def test_identity(self):
        x = np.zeros(1600, dtype=np.float32)
        np.testing.assert_array_equal(listen._resample(x, 16000, 16000), x)

    def test_downsample_length(self):
        x = np.sin(np.linspace(0, 100, 48000)).astype(np.float32)
        y = listen._resample(x, 48000, 16000)
        self.assertEqual(len(y), 16000)


class EarsLifecycle(unittest.TestCase):
    def _ears(self, wav_path):
        return listen.Ears(glossary=[], source_factory=lambda: listen.FileSource(wav_path))

    def _write_wav(self, pcm_f32, sr=16000):
        path = Path(tempfile.mkdtemp()) / "test.wav"
        with wavmod.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(sr)
            w.writeframes((pcm_f32 * 32767).astype("<i2").tobytes())
        return path

    def test_no_arecord_is_graceful(self):
        ears = listen.Ears(source_factory=listen.ArecordSource, glossary=[])
        # no live mic capture asserted here: only that start/stop cycle is safe
        if listen.shutil.which("arecord") is None:
            self.assertFalse(ears.start())

    def test_file_source_roundtrip_shapes(self):
        # 1s of quiet + engine-shaped noise: VAD may or may not fire, but the
        # pipeline must run end-to-end and return a string (possibly empty).
        if not (MODELS / "silero_vad.onnx").exists():
            self.skipTest("silero_vad.onnx not downloaded")
        if not (MODELS / "kokoro-v1.0.onnx").exists() or not SAMPLES.exists():
            self.skipTest("no kokoro sample to play through the ears")
        import soundfile as sf
        wave, sr = sf.read(str(SAMPLES / "heart_status.wav"), dtype="float32")
        if wave.ndim > 1:
            wave = wave.mean(axis=1)
        if sr != listen.SAMPLE_RATE:
            wave = listen._resample(wave, sr, listen.SAMPLE_RATE)
        quiet = np.zeros(listen.SAMPLE_RATE, dtype=np.float32)
        path = self._write_wav(np.concatenate([quiet, wave, quiet]))
        ears = self._ears(path)
        self.assertTrue(ears.start())
        while ears.listening:
            import time
            time.sleep(0.1)
        text = ears.stop(timeout=180)
        self.assertIsInstance(text, str)
        self.assertIn("auth", text.lower())
        ears.transcriber._model = None   # release the 600MB model

    def test_armed_dispatch_without_wake_word(self):
        # arm_next: the utterance dispatches as-is with no wake word in it.
        if not (MODELS / "silero_vad.onnx").exists():
            self.skipTest("silero_vad.onnx not downloaded")
        if not (MODELS / "kokoro-v1.0.onnx").exists() or not SAMPLES.exists():
            self.skipTest("no kokoro sample to play through the ears")
        import time

        import soundfile as sf
        wave, sr = sf.read(str(SAMPLES / "heart_status.wav"), dtype="float32")
        if wave.ndim > 1:
            wave = wave.mean(axis=1)
        if sr != listen.SAMPLE_RATE:
            wave = listen._resample(wave, sr, listen.SAMPLE_RATE)
        quiet = np.zeros(listen.SAMPLE_RATE, dtype=np.float32)
        path = self._write_wav(np.concatenate([quiet, wave, quiet]))
        got: list[str] = []
        ears = listen.Ears(glossary=[], mode="wake",
                           wake_words=["notaword"],          # gate could never fire
                           on_command=got.append,
                           source_factory=lambda: listen.FileSource(path))
        ears.arm_next = True
        ears.start()
        deadline = time.monotonic() + 120
        while ears.listening and time.monotonic() < deadline:
            time.sleep(0.2)
        ears.transcriber._model = None   # release the 600MB model
        self.assertEqual(len(got), 1)   # dispatched through arm_next, not the gate
        self.assertIn("auth", got[0].lower())


class DeviceFallback(unittest.TestCase):
    """A pinned pcm that's busy or gone falls back to the shared PipeWire
    route instead of leaving her deaf."""

    def _popen(self, fail_on):
        real_popen = listen.subprocess.Popen
        seen = []

        def fake(cmd, **kw):
            dev = cmd[cmd.index("-D") + 1] if "-D" in cmd else None
            seen.append(dev)
            if dev in fail_on:
                return real_popen(["sh", "-c", f"echo '{fail_on[dev]}' >&2; exit 1"], **kw)
            return real_popen(["sh", "-c", f"head -c {listen.FRAME * 2 * 3} /dev/zero"], **kw)
        return fake, seen

    def test_busy_pinned_device_uses_pipewire(self):
        fake, seen = self._popen({"plughw:CARD=Talk": "audio open error: Device or resource busy"})
        src = listen.ArecordSource(device="plughw:CARD=Talk")
        with mock.patch.object(listen.subprocess, "Popen", fake):
            frames = list(src.frames())
        self.assertEqual(seen, ["plughw:CARD=Talk", "pipewire"])
        self.assertEqual(len(frames), 3)
        self.assertEqual(src.using, "pipewire")

    def test_unplugged_device_uses_pipewire(self):
        fake, seen = self._popen({"plughw:CARD=Talk": "cannot find card 'Talk'"})
        src = listen.ArecordSource(device="plughw:CARD=Talk")
        with mock.patch.object(listen.subprocess, "Popen", fake):
            list(src.frames())
        self.assertEqual(src.using, "pipewire")

    def test_working_device_is_kept(self):
        fake, seen = self._popen({})
        src = listen.ArecordSource(device="plughw:CARD=Talk")
        with mock.patch.object(listen.subprocess, "Popen", fake):
            list(src.frames())
        self.assertEqual(seen, ["plughw:CARD=Talk"])
        self.assertEqual(src.using, "plughw:CARD=Talk")

    def test_stalled_fallback_raises_instead_of_hanging(self):
        """PipeWire can't reach a device another process holds raw: it opens
        and then delivers nothing. That must fail fast so the retry loop runs."""
        import time
        real_popen = listen.subprocess.Popen

        def fake(cmd, **kw):
            dev = cmd[cmd.index("-D") + 1]
            if dev == "plughw:CARD=Talk":
                return real_popen(["sh", "-c", "echo 'Device or resource busy' >&2; exit 1"], **kw)
            return real_popen(["sleep", "30"], **kw)
        src = listen.ArecordSource(device="plughw:CARD=Talk")
        src.FALLBACK_WAIT_S = 0.2
        t0 = time.monotonic()
        with mock.patch.object(listen.subprocess, "Popen", fake):
            with self.assertRaises(listen.MicError) as cm:
                list(src.frames())
        self.assertLess(time.monotonic() - t0, 5)
        self.assertIn("busy", str(cm.exception).lower())

    def test_no_pinned_device_no_fallback(self):
        self.assertIsNone(listen.ArecordSource().fallback)


class ClippedOnset(unittest.TestCase):
    """Measured on the user's own voice: VAD latency clips the 'A' of Arwen."""

    def test_clipped_spellings_wake(self):
        for tok in ("Rwin,", "rwand", "Rwen"):
            self.assertTrue(listen.is_wake_word(tok, ["arwen"]), tok)

    def test_preroll_is_half_a_second(self):
        ep = listen.Endpoint()
        self.assertGreaterEqual(ep.preroll_frames * listen.FRAME_S, 0.45)


class MicCheck(unittest.TestCase):
    def setUp(self):
        if not (MODELS / "silero_vad.onnx").exists():
            self.skipTest("silero_vad.onnx not downloaded")

    def _src(self, pcm):
        class Src:
            device = "test"

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def frames(self):
                for i in range(0, len(pcm), listen.FRAME):
                    yield pcm[i:i + listen.FRAME]
        return Src

    def test_flat_noise_is_called_out(self):
        rng = np.random.default_rng(1)
        pcm = rng.integers(-300, 300, listen.SAMPLE_RATE * 2).astype("<i2")
        res = listen.mic_check(1.5, source_factory=self._src(pcm), transcriber=object())
        self.assertEqual(res["device"], "test")
        self.assertLess(res["vad_max"], 0.5)
        self.assertIn("muted", res["verdict"])
        self.assertEqual(res["text"], "")

    def test_no_audio(self):
        res = listen.mic_check(1, source_factory=self._src(np.zeros(0, dtype="<i2")))
        self.assertIn("no audio", res["verdict"])


if __name__ == "__main__":
    unittest.main()


class WakeGate(unittest.TestCase):
    """Parakeet's spellings of a spoken 'Arwen' (measured with TTS):
    Arwind / Arwin / Arwent. The gate must take them, and nothing looser."""

    def test_measured_mishearings_wake(self):
        for tok in ("Arwen", "arwind", "Arwin.", "arwent", "Erwin", "Irwin"):
            self.assertTrue(listen.is_wake_word(tok, ["arwen"]), tok)

    def test_lookalike_words_do_not(self):
        for tok in ("aren", "warren", "aaron", "win", "our", "wind"):
            self.assertFalse(listen.is_wake_word(tok, ["arwen"]), tok)

    def _gate(self, heard: str) -> list[str]:
        got: list[str] = []

        class Fake:
            def transcribe(self, pcm, sr=16000):
                return heard

        ears = listen.Ears(transcriber=Fake(), glossary=[], mode="wake",
                           wake_words=["arwen"], on_command=got.append)
        ears._handle_wake(np.zeros(1600, dtype=np.float32))
        return got

    def test_bare_name_as_heard_fires_empty_command(self):
        self.assertEqual(self._gate("Arwind."), [""])

    def test_command_after_misheard_name(self):
        self.assertEqual(self._gate("Arwin open the tests."), ["open the tests"])

    def test_no_name_no_dispatch(self):
        self.assertEqual(self._gate("aren't you done yet"), [])


class MicFailures(unittest.TestCase):
    def test_busy_device_raises_with_reason(self):
        real_popen = listen.subprocess.Popen

        def fake_popen(cmd, **kw):
            return real_popen(["sh", "-c", "echo 'arecord: main:850: audio open error: "
                               "Device or resource busy' >&2; exit 1"], **kw)

        with mock.patch.object(listen.subprocess, "Popen", fake_popen):
            with self.assertRaises(listen.MicError) as cm:
                list(listen.ArecordSource(device="plughw:CARD=Talk").frames())
        self.assertIn("busy", str(cm.exception))
        self.assertIn("another app has the mic", str(cm.exception))

    def test_wake_mode_retries_until_the_mic_frees_up(self):
        if not (MODELS / "silero_vad.onnx").exists():
            self.skipTest("silero_vad.onnx not downloaded")
        import time
        calls = {"n": 0}

        class Flaky:
            finite = True

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def frames(self):
                calls["n"] += 1
                if calls["n"] == 1:
                    raise listen.MicError("Device or resource busy")
                for _ in range(5):
                    yield np.zeros(listen.FRAME, dtype="<i2")

        states: list = []
        ears = listen.Ears(glossary=[], mode="wake", source_factory=Flaky,
                           on_mic=states.append, retry_s=0.05)
        self.assertTrue(ears.start())
        deadline = time.monotonic() + 10
        while ears.listening and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertFalse(ears.listening)
        self.assertEqual(calls["n"], 2)                  # failed once, reopened
        self.assertEqual(states, ["Device or resource busy", None])
