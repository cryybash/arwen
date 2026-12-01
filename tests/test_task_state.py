"""Tests for the durable task state: plan + work log in the system prompt.

These are what keep a long task on course after auto-compaction. The plan used
to live only in a tool result (which compaction summarizes away), and nothing
recorded which files had already been read or written — so a compacted session
re-read the same headers and rebuilt the same files.
"""

import os
import tempfile
import unittest
from pathlib import Path

_TMP = tempfile.mkdtemp(prefix="arwen-test-state-")
os.environ["ARWEN_CONFIG_DIR"] = str(Path(_TMP) / "cfg")

import arwen
import tools


class TaskStateTest(unittest.TestCase):
    def setUp(self):
        arwen.WORK_LOG.clear()
        arwen.TASK_NOTES.clear()
        tools.PLAN.clear()

    def tearDown(self):
        arwen.WORK_LOG.clear()
        arwen.TASK_NOTES.clear()
        tools.PLAN.clear()

    def test_plan_is_injected_into_every_system_prompt(self):
        tools.PLAN[:] = [
            {"step": "write the physics engine", "status": "in_progress"},
            {"step": "add the renderer", "status": "pending"},
        ]
        prompt = arwen.build_system_prompt("", native=True)
        self.assertIn("Plan (persists across compaction", prompt)
        self.assertIn("write the physics engine", prompt)
        self.assertIn("add the renderer", prompt)

    def test_work_log_records_actions_without_flooding(self):
        arwen._log_work("read_file", {"path": "src/a.cpp"}, "File: src/a.cpp")
        arwen._log_work("read_file", {"path": "src/a.cpp"}, "File: src/a.cpp")
        self.assertEqual(len(arwen.WORK_LOG), 1)          # immediate duplicate collapsed

        arwen._log_work("write_file", {"path": "src/b.cpp"}, "Written 100 chars")
        arwen._log_work("run_shell", {"command": "make"}, "\n[stderr]\nerror: boom")
        self.assertIn("created src/b.cpp", arwen.WORK_LOG)
        self.assertTrue(any("make" in e and "FAILED" in e for e in arwen.WORK_LOG))

        prompt = arwen.build_system_prompt("", native=True)
        self.assertIn("Work log (already done in this task", prompt)
        self.assertIn("src/b.cpp", prompt)

    def test_work_log_is_bounded(self):
        for i in range(arwen.WORK_LOG_MAX + 20):
            arwen._log_work("read_file", {"path": f"f{i}.c"}, "x")
        self.assertLessEqual(len(arwen.WORK_LOG), arwen.WORK_LOG_MAX)

    def test_plan_remaining_ignores_done_steps(self):
        tools.PLAN[:] = [
            {"step": "done step", "status": "done"},
            {"step": "open step", "status": "in_progress"},
        ]
        remaining = arwen._plan_remaining()
        self.assertEqual([s["step"] for s in remaining], ["open step"])


class TaskStatePersistenceTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self._cache = arwen.CACHE_DIR
        self._work = arwen.WORK_DIR
        arwen.CACHE_DIR = Path(self.tmp.name)
        arwen.WORK_DIR = str(Path(self.tmp.name) / "project")
        Path(arwen.WORK_DIR).mkdir()
        arwen.WORK_LOG.clear()
        tools.PLAN.clear()

    def tearDown(self):
        arwen.CACHE_DIR = self._cache
        arwen.WORK_DIR = self._work
        arwen.WORK_LOG.clear()
        tools.PLAN.clear()
        self.tmp.cleanup()

    def test_roundtrip_restores_plan_and_work_log(self):
        tools.PLAN[:] = [{"step": "physics", "status": "in_progress"}]
        arwen._log_work("write_file", {"path": "src/m.cpp"}, "Written")
        arwen._save_task_state()

        tools.PLAN.clear()
        arwen.WORK_LOG.clear()
        self.assertTrue(arwen._load_task_state())
        self.assertEqual(tools.PLAN[0]["step"], "physics")
        self.assertIn("created src/m.cpp", arwen.WORK_LOG)
        self.assertIn("/resume", arwen._task_state_hint())

    def test_expired_state_is_not_restored_and_is_removed(self):
        tools.PLAN[:] = [{"step": "old", "status": "pending"}]
        arwen._save_task_state()
        path = arwen._task_state_path()
        data = __import__("json").loads(path.read_text())
        data["saved_at"] = "2020-01-01T00:00:00"
        path.write_text(__import__("json").dumps(data))

        tools.PLAN.clear()
        self.assertFalse(arwen._load_task_state())
        self.assertFalse(path.exists())

    def test_state_for_another_directory_is_ignored(self):
        tools.PLAN[:] = [{"step": "someone else's", "status": "pending"}]
        arwen._save_task_state()
        path = arwen._task_state_path()
        data = __import__("json").loads(path.read_text())
        data["work_dir"] = str(Path(self.tmp.name) / "different")
        path.write_text(__import__("json").dumps(data))

        tools.PLAN.clear()
        self.assertFalse(arwen._load_task_state())

    def test_transient_model_error_retries_instead_of_ending_the_turn(self):
        import llm

        def reply(text):
            return {"content": text, "tool_calls": [], "raw_tool_calls": [],
                    "usage": {"prompt": 10, "eval": 1}}

        script = [llm.LLMError("connection reset"), reply("Recovered.")]
        calls = []

        def fake(conversation, system, **kw):
            calls.append(1)
            item = script.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

        old_chat, old_sleep = llm.chat_with_fallback, arwen.time.sleep
        llm.chat_with_fallback = fake
        arwen.time.sleep = lambda s: None
        arwen.MODE = "chat"
        try:
            out = arwen.chat("do it", "")
        finally:
            llm.chat_with_fallback = old_chat
            arwen.time.sleep = old_sleep
        self.assertEqual(out, "Recovered.")
        self.assertEqual(len(calls), 2)
        self.assertIn("retry", arwen.STATS["nudges"])


if __name__ == "__main__":
    unittest.main()
