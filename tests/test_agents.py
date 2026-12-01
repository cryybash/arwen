import json
import os
import tempfile
import unittest
from pathlib import Path

_TMP = tempfile.mkdtemp(prefix="arwen-test-ag-")
os.environ["ARWEN_CONFIG_DIR"] = str(Path(_TMP) / "cfg")

import llm as real_llm
import research
import subagents
import tools


class FakeLLM:
    """Scripted chat_with_fallback for subagents: pops one reply per call."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def chat_with_fallback(self, conv, system, **kw):
        self.calls.append({"conv": [dict(m) for m in conv], "system": system, **kw})
        return self.script.pop(0)


def reply(content="", calls=None):
    calls = calls or []
    return {"content": content, "tool_calls": calls,
            "raw_tool_calls": [{"name": c["tool"], "arguments": c.get("args", {}), "id": f"call_{i}"}
                               for i, c in enumerate(calls)],
            "usage": {"prompt": 1, "eval": 1, "llm_calls": 1}}


class SubagentTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        tools.PROJECT_DIR = self.tmp.name
        f = Path(self.tmp.name) / "note.txt"
        f.write_text("the secret is 42")

    def tearDown(self):
        self.tmp.cleanup()

    def test_explore_role_reads_and_reports(self):
        fake = FakeLLM([
            reply(calls=[{"tool": "read_file", "args": {"path": "note.txt"}}]),
            reply(content="FOUND: the secret is 42"),
        ])
        subagents.llm = fake
        try:
            report = subagents.run_subagent("find the secret in note.txt", role="explore")
        finally:
            subagents.llm = real_llm
        self.assertIn("42", report)
        # tool schema was scoped to the explore role
        schema_names = {t["function"]["name"] for t in fake.calls[0]["tools_schema"]}
        self.assertIn("read_file", schema_names)
        self.assertNotIn("write_file", schema_names)
        self.assertNotIn("web_search", schema_names)
        # the tool result was fed back into the child conversation
        tool_msgs = [m for m in fake.calls[1]["conv"] if m["role"] == "tool"]
        self.assertIn("42", tool_msgs[0]["content"])

    def test_write_tools_refused(self):
        fake = FakeLLM([
            reply(calls=[{"tool": "write_file", "args": {"path": "evil.txt", "content": "x"}}]),
            reply(content="couldn't write"),
        ])
        subagents.llm = fake
        try:
            subagents.run_subagent("try to write a file", role="explore")
        finally:
            subagents.llm = real_llm
        tool_msgs = [m for m in fake.calls[1]["conv"] if m["role"] == "tool"]
        self.assertIn("not available to a subagent", tool_msgs[0]["content"])
        self.assertFalse((Path(self.tmp.name) / "evil.txt").exists())

    def test_system_prompt_carries_mission(self):
        fake = FakeLLM([reply(content="ok")])
        subagents.llm = fake
        try:
            subagents.run_subagent("MISSION TEXT", role="general")
        finally:
            subagents.llm = real_llm
        self.assertIn("MISSION TEXT", fake.calls[0]["system"])

    def test_round_limit_stops(self):
        script = [reply(calls=[{"tool": "read_file", "args": {"path": "note.txt"}}]) for _ in range(20)]
        fake = FakeLLM(script)
        subagents.llm = fake
        try:
            subagents.run_subagent("loop forever", role="explore", max_rounds=3)
        finally:
            subagents.llm = real_llm
        self.assertEqual(len(fake.calls), 4)  # max_rounds + 1


class ResearchTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old_cwd = os.getcwd()
        os.chdir(self.tmp.name)

    def tearDown(self):
        os.chdir(self.old_cwd)
        self.tmp.cleanup()

    def test_digest_keeps_current_project_and_skips_tool_noise(self):
        conv = [
            {"role": "user", "content": "We are building a black hole simulation in C++."},
            {"role": "assistant", "content": "I'll research the physics first."},
            {"role": "tool", "content": "x" * 5000},
            {"role": "user", "content": "Now plan the renderer."},
        ]
        text = research.digest(conv, drop_last_user=True)
        self.assertIn("black hole simulation in C++", text)
        self.assertNotIn("x" * 100, text)
        self.assertNotIn("Now plan the renderer.", text)

    def test_digest_is_capped_from_the_end(self):
        conv = [{"role": "user", "content": f"turn {i} " + "z" * 100} for i in range(50)]
        text = research.digest(conv, max_chars=600, per_message=120)
        self.assertLessEqual(len(text), 600)
        self.assertIn("turn 49", text)
        self.assertNotIn("turn 0 ", text)

    def test_context_message_records_the_report(self):
        msg = research.context_message("black holes", "REPORT BODY", "research/bh.md")
        self.assertIn("black holes", msg)
        self.assertIn("research/bh.md", msg)
        self.assertIn("REPORT BODY", msg)

    def test_context_message_is_capped(self):
        msg = research.context_message("q", "r" * 500, "p.md", cap=100)
        self.assertIn("continues in the file", msg)
        self.assertLess(len(msg), 500)

    def test_pipeline_plan_gather_synthesize(self):
        # plan: returns a JSON array; synth: returns a report
        llm_calls = [
            {"content": '["what is X?", "how does Y work?"]', "tool_calls": [],
             "raw_tool_calls": [], "usage": {}},
            {"content": "FINAL REPORT: X is a thing. Sources: [1]", "tool_calls": [],
             "raw_tool_calls": [], "usage": {}},
        ]

        def fake_chat(conv, system, **kw):
            return llm_calls.pop(0)

        def fake_subagent(task, role="general", model=None, think="low", max_rounds=12):
            self.assertIn(role, ("research",))
            self.assertIn(task, ("Sub-question: what is X?\n\nParent research question (for context): what is X, really?\n\n"
                                 "Run several differently-phrased web_search queries, then web_fetch and read the "
                                 "3-6 most promising sources. Return dense findings as bullets with source URLs. "
                                 "Note disagreements between sources and any gaps you couldn't resolve.",
                                 "Sub-question: how does Y work?\n\nParent research question (for context): what is X, really?\n\n"
                                 "Run several differently-phrased web_search queries, then web_fetch and read the "
                                 "3-6 most promising sources. Return dense findings as bullets with source URLs. "
                                 "Note disagreements between sources and any gaps you couldn't resolve."))
            return f"findings for {task.splitlines()[0]}"

        old_chat, old_sub = research.llm.chat_with_fallback, research.run_subagent
        research.llm.chat_with_fallback = fake_chat
        research.run_subagent = fake_subagent
        try:
            text, path = research.deep_research("what is X, really?")
        finally:
            research.llm.chat_with_fallback = old_chat
            research.run_subagent = old_sub
        self.assertIn("FINAL REPORT", text)
        self.assertTrue(Path(path).exists())
        self.assertIn("FINAL REPORT", Path(path).read_text())

    def test_pipeline_carries_project_context(self):
        calls = [
            {"content": '["which metric?"]', "tool_calls": [], "raw_tool_calls": [], "usage": {}},
            {"content": "REPORT", "tool_calls": [], "raw_tool_calls": [], "usage": {}},
        ]
        seen_tasks, seen_systems = [], []

        def fake_chat(conv, system, **kw):
            seen_systems.append(system + "\n" + str(conv))
            return calls.pop(0)

        def fake_subagent(task, role="general", model=None, think="low", max_rounds=12):
            seen_tasks.append(task)
            return "findings"

        old_chat, old_sub = research.llm.chat_with_fallback, research.run_subagent
        research.llm.chat_with_fallback = fake_chat
        research.run_subagent = fake_subagent
        try:
            research.deep_research("what metric?", context="We are simulating a black hole in C++.")
        finally:
            research.llm.chat_with_fallback = old_chat
            research.run_subagent = old_sub
        self.assertIn("black hole in C++", seen_tasks[0])
        self.assertTrue(any("black hole in C++" in s for s in seen_systems))

    def test_broken_planner_falls_back_to_single_question(self):
        calls = [
            {"content": "I cannot produce JSON", "tool_calls": [], "raw_tool_calls": [], "usage": {}},
            {"content": "REPORT", "tool_calls": [], "raw_tool_calls": [], "usage": {}},
        ]

        def fake_chat(conv, system, **kw):
            return calls.pop(0)

        seen = []

        def fake_subagent(task, role="general", model=None, think="low", max_rounds=12):
            seen.append(task)
            return "some findings"

        old_chat, old_sub = research.llm.chat_with_fallback, research.run_subagent
        research.llm.chat_with_fallback = fake_chat
        research.run_subagent = fake_subagent
        try:
            text, path = research.deep_research("direct question")
        finally:
            research.llm.chat_with_fallback = old_chat
            research.run_subagent = old_sub
        self.assertEqual(len(seen), 1)
        self.assertIn("direct question", seen[0])


if __name__ == "__main__":
    unittest.main()
