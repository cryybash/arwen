"""Tests for voice.py — spoken output (slice 1). No model is loaded here: the engine
and player are injected fakes, and the config is pointed at a temp file via env."""

import json
import os
import queue
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np

import gpu
import voice


def _tmp_voice_file(tmpdir: str) -> Path:
    p = Path(tmpdir) / "voice.json"
    os.environ["ARWEN_VOICE_FILE"] = str(p)
    return p


class FakeEngine:
    """Records synthesis calls, returns a knowable waveform."""

    def __init__(self):
        self.calls = []
        self._cv = threading.Condition()
        self.emotion_pacing = True             # Kokoro-like: pace comes from the Speaker

    def synthesize(self, text, spec, lang="en-us", emotion="warm"):
        with self._cv:
            self.calls.append({"text": text, "spec": spec, "lang": lang, "emotion": emotion})
            self._cv.notify_all()
        sr = voice.SAMPLE_RATE
        audio = np.zeros(int(sr * 0.02), dtype=np.float32) + 0.1
        return audio, sr


class PlayerRecorder:
    """Stands in for the aplay/ffmpeg chain: records written bytes per instance."""

    instances = []

    def __init__(self, tag=""):
        self.tag = tag
        self.pid = 0
        self.buffer = bytearray()
        self.stdin = self
        self.terminated = False
        PlayerRecorder.instances.append(self)

    def write(self, data):
        self.buffer.extend(data)

    def flush(self):
        pass

    def close(self):
        pass

    def poll(self):
        return None

    def terminate(self):
        self.terminated = True

    def kill(self):
        self.terminated = True

    def wait(self, timeout=None):
        return 0


class FakePopen:
    """player_factory hook returning a recorder instead of a real process."""

    def __init__(self):
        self.log = []

    def __call__(self, args_list, **kwargs):
        self.log.append(args_list)
        return PlayerRecorder("|".join(args_list))


class SpokenForm(unittest.TestCase):
    def test_code_fence_dropped(self):
        text = "Done. Here is the fix:\n```python\nx = 1\ny = 2\n```\nTests pass."
        out = voice.spoken_form(text)
        self.assertNotIn("x = 1", out)
        self.assertIn("code is on screen", out)
        self.assertIn("Tests pass", out)

    def test_traceback_dropped(self):
        text = ("It failed.\nTraceback (most recent call last):\n"
                "  File \"x.py\", line 1\nValueError: no\nI'm fixing it.")
        out = voice.spoken_form(text)
        self.assertNotIn("ValueError", out)
        self.assertIn("traceback is on screen", out)
        self.assertIn("fixing it", out)

    def test_table_dropped(self):
        text = "Two options:\n| a | b |\n| 1 | 2 |\nI'd take the first."
        out = voice.spoken_form(text)
        self.assertNotIn("|", out)
        self.assertIn("table on screen", out)
        self.assertIn("first", out)

    def test_diff_lines_dropped(self):
        text = "Change made:\n--- a/f.py\n+++ b/f.py\n@@ -1 +1 @@\n-x=1\n+y=2\nSafe now."
        out = voice.spoken_form(text)
        self.assertNotIn("x=1", out)
        self.assertIn("diff is on screen", out)
        self.assertIn("Safe now", out)

    def test_paths_and_urls(self):
        out = voice.spoken_form("See src/llm.py and https://example.com/x for details. Done.")
        self.assertNotIn("src/llm.py", out)
        self.assertNotIn("https://", out)
        self.assertIn("on screen", out)

    def test_inline_code_and_markdown(self):
        out = voice.spoken_form("Set `num_ctx` to **32k** now.")
        self.assertNotIn("`", out)
        self.assertNotIn("**", out)
        self.assertIn("num_ctx", out)
        self.assertIn("32k", out)

    def test_sentence_cap(self):
        text = " ".join(f"Sentence number {i} is here." for i in range(10))
        out = voice.spoken_form(text, max_sentences=3)   # opt-in cap
        self.assertLessEqual(out.count("."), 4)  # 3 sentences + cap note
        self.assertIn("on screen", out)

    def test_no_cap_reads_everything(self):
        text = " ".join(f"Sentence number {i} is here." for i in range(10))
        out = voice.spoken_form(text)                    # default: every last word
        for i in range(10):
            self.assertIn(f"Sentence number {i} is here.", out)
        self.assertNotIn("on screen", out)

    def test_empty_and_unspeakable(self):
        self.assertEqual(voice.spoken_form(""), "")
        self.assertEqual(voice.spoken_form("```\n```\n"), "The reply is on screen.")


class SplitSentences(unittest.TestCase):
    def test_basic(self):
        parts = voice.split_sentences("First one. Second one! Third?")
        self.assertEqual(parts, ["First one.", "Second one!", "Third?"])

    def test_decimals_and_versions(self):
        parts = voice.split_sentences("Pi is 3.14 and we shipped v1.0 today.")
        self.assertEqual(len(parts), 1)

    def test_abbreviations(self):
        parts = voice.split_sentences("Use e.g. the config. Then run it.")
        self.assertEqual(len(parts), 2)


class Config(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = _tmp_voice_file(self.tmp.name)
        os.environ.pop("ARWEN_VOICE_FILE", None)
        os.environ["ARWEN_VOICE_FILE"] = str(self.path)

    def tearDown(self):
        os.environ.pop("ARWEN_VOICE_FILE", None)
        self.tmp.cleanup()

    def test_missing_file_gives_defaults(self):
        cfg = voice.load_config()
        self.assertEqual(cfg["default"], "heart")
        self.assertFalse(cfg["enabled"])

    def test_roundtrip_and_permissions(self):
        cfg = voice.load_config()
        cfg["enabled"] = True
        voice.save_config(cfg)
        self.assertEqual(json.loads(self.path.read_text())["enabled"], True)
        mode = self.path.stat().st_mode & 0o777
        self.assertEqual(mode, 0o600)

    def test_broken_file_falls_back(self):
        self.path.write_text("{not json")
        self.assertEqual(voice.load_config()["default"], "heart")

    def test_set_default_persists_and_extends_favorites(self):
        cfg = voice.set_default("lily")
        self.assertEqual(cfg["default"], "lily")
        self.assertIn("lily", cfg["favorites"])
        self.assertEqual(voice.load_config()["default"], "lily")

    def test_set_default_unknown_voice(self):
        with self.assertRaises(KeyError):
            voice.set_default("nope")

    def test_voice_spec_overrides(self):
        cfg = voice.load_config()
        cfg["voices"]["lily"] = {"speed": 0.9}
        spec = voice.voice_spec(cfg, "lily")
        self.assertEqual(spec["speed"], 0.9)
        self.assertEqual(spec["spec"], "bf_lily")   # cast base preserved


class Speaker(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = _tmp_voice_file(self.tmp.name)
        self.cfg = voice.load_config()
        self.cfg["enabled"] = True
        self.cfg["default"] = "heart"
        self.engine = FakeEngine()
        self.factory = FakePopen()
        PlayerRecorder.instances = []          # isolate the recorder log per test
        self.spk = voice.Speaker(cfg=self.cfg, engine=self.engine,
                                 player_factory=self.factory)

    def tearDown(self):
        self.spk.close()
        os.environ.pop("ARWEN_VOICE_FILE", None)
        self.tmp.cleanup()

    def test_disabled_says_nothing(self):
        self.cfg["enabled"] = False
        self.spk.say("Hello there. This is a test.")
        self.assertEqual(self.engine.calls, [])

    def test_sentences_queued_in_order(self):
        self.spk.say("First sentence here. Second one follows.")
        self.assertTrue(self.spk.flush())
        texts = [c["text"] for c in self.engine.calls]
        self.assertEqual(texts, ["First sentence here.", "Second one follows."])
        self.assertEqual(self.engine.calls[0]["spec"], "af_heart")

    def test_new_turn_supersedes_previous(self):
        self.spk.say("Old sentence one. Old sentence two.")
        self.spk.say("New sentence.")
        self.assertTrue(self.spk.flush())
        texts = [c["text"] for c in self.engine.calls]
        self.assertNotIn("Old sentence one.", texts)
        self.assertIn("New sentence.", texts)

    def test_stop_silences_player(self):
        self.spk.say("A sentence to play.")
        self.assertTrue(self.spk.flush())
        procs = [p for p in PlayerRecorder.instances]
        self.assertTrue(procs)
        self.spk.stop()
        self.assertTrue(all(p.terminated for p in procs))

    def test_pcm_written_to_player(self):
        self.spk.say("Play me.")
        self.assertTrue(self.spk.flush())
        heard = b"".join(p.buffer for p in PlayerRecorder.instances)
        self.assertGreater(len(heard), 0)
        self.assertEqual(len(heard) % 2, 0)  # int16 frames

    def test_pace_uses_ffmpeg_chain(self):
        self.cfg["default"] = "lily"          # speed 0.95 -> atempo in the chain
        self.spk.say("Slower please.")
        self.assertTrue(self.spk.flush())
        self.assertTrue(any("atempo=0.95" in " ".join(args) for args in self.factory.log))


class DirectEmotion(unittest.TestCase):
    def test_punctuation_beats_cues(self):
        self.assertEqual(voice.direct_emotion("Is this right?"), "curious")
        self.assertEqual(voice.direct_emotion("Perfect!"), "excited")

    def test_cue_words(self):
        self.assertEqual(voice.direct_emotion("Great, all tests pass now."), "excited")
        self.assertEqual(voice.direct_emotion("Sorry, that failed."), "sympathetic")
        self.assertEqual(voice.direct_emotion("Hmm, let me think."), "pondering")
        self.assertEqual(voice.direct_emotion("Quick heads up before we commit."), "brisk")

    def test_default_is_warm(self):
        self.assertEqual(voice.direct_emotion("The file is saved."), "warm")

    def test_knob_tables_cover_every_emotion(self):
        emos = {"warm", "excited", "sympathetic", "curious", "pondering", "brisk", "serious"}
        self.assertEqual(set(voice.KOKORO_PACE), emos)
        self.assertEqual(set(voice.PAUSE_AFTER), emos)
        self.assertEqual(set(voice.CHATTERBOX_EMOTION), emos)

    def test_pause_bounds(self):
        for secs in voice.PAUSE_AFTER.values():
            self.assertGreaterEqual(secs, 0.0)
            self.assertLessEqual(secs, 0.5)


class EmotionWiring(unittest.TestCase):
    """The director is in the loop: the queue carries (sentence, emotion)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = _tmp_voice_file(self.tmp.name)
        self.cfg = voice.load_config()
        self.cfg["enabled"] = True
        self.engine = FakeEngine()
        self.factory = FakePopen()
        PlayerRecorder.instances = []
        self.spk = voice.Speaker(cfg=self.cfg, engine=self.engine,
                                 player_factory=self.factory)

    def tearDown(self):
        self.spk.close()
        os.environ.pop("ARWEN_VOICE_FILE", None)
        self.tmp.cleanup()

    def test_sentences_carry_emotion(self):
        self.spk.say("Sorry, the build broke. Quick fix incoming. Is it deployed?")
        self.assertTrue(self.spk.flush())
        got = [(c["text"], c["emotion"]) for c in self.engine.calls]
        self.assertIn(("Sorry, the build broke.", "sympathetic"), got)
        self.assertIn(("Quick fix incoming.", "brisk"), got)
        self.assertIn(("Is it deployed?", "curious"), got)

    def test_pause_silence_in_the_stream(self):
        # "warm" pauses 0.25 s: 24000 Hz × 0.25 s × 2 B mono s16le = 12 000 zero bytes.
        self.spk.say("One warm sentence here.")
        self.assertTrue(self.spk.flush())
        heard = b"".join(p.buffer for p in PlayerRecorder.instances)
        self.assertIn(b"\x00" * int(voice.PAUSE_AFTER["warm"] * voice.SAMPLE_RATE) * 2, heard)

    def test_kokoro_pace_scaled_by_emotion(self):
        self.spk.say("Hmm, maybe.")               # pondering: KOKORO_PACE 0.85 × heart 1.0
        self.assertTrue(self.spk.flush())
        # pondering slows the voice below the voice's own speed → atempo chain
        self.assertTrue(any("atempo=0.85" in " ".join(args) for args in self.factory.log))


class EngineSelection(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = _tmp_voice_file(self.tmp.name)
        self.cfg = voice.load_config()
        self.cfg["enabled"] = True
        PlayerRecorder.instances = []

    def tearDown(self):
        os.environ.pop("ARWEN_VOICE_FILE", None)
        self.tmp.cleanup()

    def test_kokoro_is_the_default_engine(self):
        self.assertEqual(self.cfg.get("engine"), "kokoro-82M")

    def test_studio_load_failure_falls_back_to_kokoro(self):
        class BrokenStudio:
            def __init__(self, *a, **k):
                raise gpu.VramError("only 512 MiB free, need 6144 MiB")
        orig = voice.ChatterboxEngine
        voice.ChatterboxEngine = BrokenStudio
        try:
            self.cfg["engine"] = "chatterbox-turbo"
            engine = FakeEngine()
            spk = voice.Speaker(cfg=self.cfg, player_factory=FakePopen())
            try:
                spk.say("Fallback please.")
                self.assertTrue(spk.flush())
                self.assertEqual(len(engine.calls), 0)   # the fake wasn't wired in…
                self.assertIn("only 512 MiB free", spk.fallback_reason)
            finally:
                spk.close()
        finally:
            voice.ChatterboxEngine = orig

    def test_studio_refusal_message_reaches_user(self):
        class BrokenStudio:
            def __init__(self, *a, **k):
                raise ImportError("chatterbox not installed in this venv")
        orig = voice.ChatterboxEngine
        voice.ChatterboxEngine = BrokenStudio
        try:
            self.cfg["engine"] = "chatterbox-turbo"
            spk = voice.Speaker(cfg=self.cfg, player_factory=FakePopen())
            try:
                spk.say("Hello.")
                self.assertTrue(spk.flush())
                self.assertIn("chatterbox not installed", spk.fallback_reason)
            finally:
                spk.close()
        finally:
            voice.ChatterboxEngine = orig


# A stand-in worker process speaking ChatterboxEngine's exact protocol — no
# torch, no model; it proves the pipe, not the GPU.
FAKE_WORKER = """
import json, struct, sys
init = json.loads(sys.stdin.readline())
sr = 24000
out = sys.stdout.buffer
out.write(b"loaded PerthNet (Implicit) at step 250,000\\n")   # the real one does this; the engine must skip it
out.write(f"READY {sr}\\n".encode())
out.flush()
for line in sys.stdin:
    req = json.loads(line)
    if req.get("op") == "quit":
        sys.exit(0)
    n = max(1, len(req["text"]))          # one sample per character, amplitude = exaggeration
    out.write(struct.pack("<II", sr, n))
    out.write(struct.pack(f"<{n}f", *([float(req.get("exaggeration", 0.45))] * n)))
    out.flush()
"""


class StudioWorker(unittest.TestCase):
    """ChatterboxEngine as a scratch-venv subprocess: protocol, refusal, cleanup."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.script = Path(self.tmp.name) / "fake_worker.py"
        self.script.write_text(FAKE_WORKER)
        self.allow = gpu.GpuBudget(need_mib=1, nvidia=lambda: (100, 16000), ollama=lambda: 0)
        os.environ.pop("ARWEN_STUDIO_PYTHON", None)

    def tearDown(self):
        self.tmp.cleanup()

    def test_protocol_roundtrip(self):
        eng = voice.ChatterboxEngine(ref_wav="ref.wav", budget=self.allow,
                                     python=sys.executable, script=str(self.script))
        try:
            self.assertEqual(eng.sr, 24000)
            audio, sr = eng.synthesize("hi!", "af_heart", emotion="excited")
            self.assertEqual(sr, 24000)
            self.assertEqual(audio.shape[0], 3)          # one sample per char
            self.assertTrue((audio == 0.7).all())        # CHATTERBOX_EMOTION excited = 0.70
        finally:
            eng.release()
        self.assertIsNone(eng._proc)

    def test_budget_refusal_never_spawns(self):
        deny = gpu.GpuBudget(need_mib=6144, nvidia=lambda: (15500, 16000), ollama=lambda: 0)
        with self.assertRaises(gpu.VramError):
            voice.ChatterboxEngine(ref_wav="r.wav", budget=deny,
                                   python=sys.executable, script=str(self.script))

    def test_missing_install_is_a_clean_error(self):
        with self.assertRaises(RuntimeError):
            voice.ChatterboxEngine(ref_wav="r.wav", budget=self.allow,
                                   python="/nonexistent/python", script=str(self.script))

    def test_no_ref_clip_is_a_clean_error(self):
        with self.assertRaises(RuntimeError):
            voice.ChatterboxEngine(ref_wav=None, budget=self.allow,
                                   python=sys.executable, script=str(self.script))

    def test_worker_death_is_a_clean_error(self):
        self.script.write_text("import sys; sys.exit(3)\n")
        with self.assertRaises(RuntimeError):
            voice.ChatterboxEngine(ref_wav="r.wav", budget=self.allow,
                                   python=sys.executable, script=str(self.script))


class StudioPlumbing(unittest.TestCase):
    """Ref plumbing, mid-session death swap, prewarm — engines all faked."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        _tmp_voice_file(self.tmp.name)
        self.cfg = voice.load_config()
        self.cfg["enabled"] = True
        self.cfg["engine"] = "chatterbox-turbo"
        self.cfg["default"] = "heart"
        self.cfg.setdefault("voices", {})["heart"] = {"ref": "/refs/heart_ref.wav"}
        PlayerRecorder.instances = []
        self._orig_cb, self._orig_kok = voice.ChatterboxEngine, voice.KokoroEngine

    def tearDown(self):
        voice.ChatterboxEngine, voice.KokoroEngine = self._orig_cb, self._orig_kok
        os.environ.pop("ARWEN_VOICE_FILE", None)
        self.tmp.cleanup()

    def test_build_engine_plumbs_the_voice_ref(self):
        recorded = {}

        class RecordingStudio:
            def __init__(self, ref_wav=None, **k):
                recorded["ref"] = ref_wav

        voice.ChatterboxEngine = lambda **k: RecordingStudio(**k)
        spk = voice.Speaker(cfg=self.cfg, player_factory=FakePopen())
        try:
            spk._build_engine()
            self.assertEqual(recorded["ref"], "/refs/heart_ref.wav")
        finally:
            spk.close()

    def test_studio_death_swaps_to_kokoro_mid_sentence(self):
        class DyingStudio:
            emotion_pacing = False

            def synthesize(self, *a, **k):
                raise RuntimeError("worker died")

            def release(self):
                pass

        kokoro = FakeEngine()
        voice.KokoroEngine = lambda *a, **k: kokoro
        spk = voice.Speaker(cfg=self.cfg, player_factory=FakePopen())
        spk.engine = DyingStudio()                    # the studio is already "loaded"
        try:
            spk.say("Hello there.")
            self.assertTrue(spk.flush())
            self.assertEqual(len(kokoro.calls), 1)    # the sentence still got spoken
            self.assertIn("worker died", spk.fallback_reason)
            self.assertIsInstance(spk.engine, FakeEngine)
        finally:
            spk.close()

    def test_prewarm_builds_once_in_background(self):
        built = []

        class OkStudio:
            emotion_pacing = False

            def __init__(self, ref_wav=None, **k):
                built.append(ref_wav)

        voice.ChatterboxEngine = lambda **k: OkStudio(**k)
        spk = voice.Speaker(cfg=self.cfg, player_factory=FakePopen())
        try:
            spk.prewarm()
            spk.prewarm()                             # idempotent: one build, not two
            deadline = time.monotonic() + 5
            while not built and time.monotonic() < deadline:
                time.sleep(0.01)
            while spk.engine is None and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertEqual(len(built), 1)
            self.assertEqual(built[0], "/refs/heart_ref.wav")
        finally:
            spk.close()

    def test_prewarm_failure_records_the_fallback(self):
        class BrokenStudio:
            def __init__(self, ref_wav=None, **k):
                raise RuntimeError("scratch venv python not found")

        voice.ChatterboxEngine = lambda **k: BrokenStudio(**k)
        voice.KokoroEngine = lambda *a, **k: FakeEngine()   # keep the 325 MB model out of the suite
        spk = voice.Speaker(cfg=self.cfg, player_factory=FakePopen())
        try:
            spk.prewarm()
            deadline = time.monotonic() + 5
            while spk.engine is None and spk.fallback_reason is None and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertIn("scratch venv", spk.fallback_reason)
        finally:
            spk.close()


class Cast(unittest.TestCase):
    def test_single_source_matches_bench(self):
        sys_path_added = str(Path(__file__).resolve().parent.parent)
        import sys
        if sys_path_added not in sys.path:
            sys.path.insert(0, sys_path_added)
        from bench.voice_cast import CAST
        ids = [row[0] for row in CAST]
        self.assertEqual(ids, list(voice.VOICES.keys()))

    def test_user_picks_present(self):
        for vid in ("heart", "lily"):
            self.assertIn(vid, voice.VOICES)


if __name__ == "__main__":
    unittest.main()
