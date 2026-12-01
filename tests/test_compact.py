"""Tests for compact.py — auto-compaction of long conversations.

Pure logic: a fake summarizer stands in for the model, so no Ollama, network
or arwen.py import is involved. The invariants that matter:
  * a tool call is never split from its results;
  * the retained tail is the newest history, verbatim;
  * a failed summarizer still compacts (deterministic digest);
  * nothing happens below the trigger (except an explicit force).
"""

import unittest

import compact


def msg(role, content="", **extra):
    return {"role": role, "content": content, **extra}


def tool_call(name="read_file", id_="call_1", **args):
    return {"name": name, "arguments": args, "id": id_}


class Sizing(unittest.TestCase):
    def test_estimate_counts_content_and_tool_arguments(self):
        messages = [
            msg("user", "x" * 400),                                 # 100
            msg("assistant", "", tool_calls=[tool_call(path="y" * 400)]),  # ~104
            msg("tool", "z" * 400, tool_name="read_file", tool_call_id="call_1"),
        ]
        self.assertGreaterEqual(compact.estimate_tokens(messages), 300)

    def test_cap_oversized_is_idempotent(self):
        messages = [msg("tool", "a" * 50000, tool_name="read_file") for _ in range(2)]
        messages.append(msg("user", "short"))
        changed = compact.cap_oversized(messages, soft_limit=8000, hard_limit=32000,
                                        protect_last=1)
        self.assertEqual(changed, 2)
        self.assertLessEqual(len(messages[0]["content"]), 8000)
        self.assertLessEqual(len(messages[1]["content"]), 8000)
        self.assertEqual(messages[2]["content"], "short")            # protected
        self.assertEqual(compact.cap_oversized(messages, soft_limit=8000,
                                               hard_limit=32000, protect_last=1), 0)


class Boundaries(unittest.TestCase):
    def test_safe_cut_never_starts_on_a_tool_result(self):
        messages = [
            msg("user", "task"),
            msg("assistant", "", tool_calls=[tool_call("read_file", "call_1")]),
            msg("tool", "result one", tool_name="read_file", tool_call_id="call_1"),
            msg("tool", "result two", tool_name="read_file", tool_call_id="call_1"),
            msg("assistant", "done"),
            msg("user", "next"),
            msg("assistant", "ok"),
        ]
        for keep_tokens in range(1, 200, 7):
            cut = compact.safe_cut(messages, keep_tokens, keep_min=1)
            if cut < len(messages):
                self.assertNotEqual(messages[cut]["role"], "tool", (keep_tokens, cut))

    def test_safe_cut_does_not_orphan_a_tool_group(self):
        # The cut must not land between an assistant tool call and its results.
        messages = [
            msg("user", "one"),
            msg("assistant", "", tool_calls=[tool_call("shell", "c1")]),
            msg("tool", "out", tool_name="shell", tool_call_id="c1"),
            msg("assistant", "two"),
            msg("user", "three"),
            msg("assistant", "four"),
        ]
        for keep_tokens in range(1, 100):
            cut = compact.safe_cut(messages, keep_tokens, keep_min=1)
            if cut < len(messages):
                self.assertNotEqual(messages[cut]["role"], "tool", (keep_tokens, cut))


class Compaction(unittest.TestCase):
    def history(self, n=10):
        out = [msg("user", "Build the feature.")]
        for i in range(n):
            out.append(msg("assistant", f"step {i}"))
            out.append(msg("tool", f"result {i} " + "x" * 400, tool_name="run_shell",
                           tool_call_id=f"c{i}"))
        out.append(msg("user", "latest request"))
        return out

    def test_compacts_older_and_keeps_recent_verbatim(self):
        messages = self.history(20)
        before_count = len(messages)
        tail_before = [dict(m) for m in messages[-3:]]
        calls = []

        def summarize(system, user):
            calls.append((system, user))
            return "SUMMARY: built the feature, tests pass."

        stats = compact.compact(messages, summarize, trigger_tokens=100,
                                keep_tokens=200, keep_min=4)
        self.assertIsNotNone(stats)
        self.assertLess(stats["after"], stats["before"])
        self.assertEqual(stats["summarized"] + stats["kept"], before_count)
        self.assertIn("SUMMARY", messages[0]["content"])
        self.assertEqual(messages[-3:], tail_before)
        self.assertTrue(calls)
        self.assertIn("exact file paths", calls[0][0])    # the compactor prompt is used

    def test_noop_below_trigger(self):
        messages = self.history(3)
        before = [dict(m) for m in messages]
        stats = compact.compact(messages, lambda s, u: "never", trigger_tokens=10**9)
        self.assertIsNone(stats)
        self.assertEqual(messages, before)

    def test_force_on_a_tiny_conversation_is_a_noop(self):
        messages = [msg("user", "hi"), msg("assistant", "hello"),
                    msg("user", "thanks"), msg("assistant", "sure"),
                    msg("user", "ok")]
        before = [dict(m) for m in messages]
        stats = compact.compact(messages, lambda s, u: "never", trigger_tokens=None,
                                keep_tokens=10, keep_min=2)
        self.assertIsNone(stats)
        self.assertEqual(messages, before)

    def test_force_ignores_trigger(self):
        messages = self.history(10)
        stats = compact.compact(messages, lambda s, u: "FORCED", trigger_tokens=None,
                                keep_tokens=100, keep_min=2)
        self.assertIsNotNone(stats)
        self.assertIn("FORCED", messages[0]["content"])

    def test_failed_summarizer_falls_back_to_digest(self):
        messages = self.history(10)

        def broken(system, user):
            raise RuntimeError("provider down")

        stats = compact.compact(messages, broken, trigger_tokens=100,
                                keep_tokens=100, keep_min=2)
        self.assertIsNotNone(stats)
        self.assertTrue(stats["fallback"])
        self.assertIn("deterministic digest", messages[0]["content"])

    def test_empty_summary_falls_back(self):
        messages = self.history(10)
        stats = compact.compact(messages, lambda s, u: "   ", trigger_tokens=100,
                                keep_tokens=100, keep_min=2)
        self.assertIsNotNone(stats)
        self.assertTrue(stats["fallback"])

    def test_tool_messages_in_the_retained_tail_stay_paired(self):
        messages = [
            msg("user", "task"),
            msg("assistant", "", tool_calls=[tool_call("read_file", "a")]),
            msg("tool", "A" * 5000, tool_name="read_file", tool_call_id="a"),
            msg("assistant", "ok"),
            msg("user", "more"),
            msg("assistant", "", tool_calls=[tool_call("read_file", "b")]),
            msg("tool", "B" * 5000, tool_name="read_file", tool_call_id="b"),
        ]
        compact.compact(messages, lambda s, u: "SUM", trigger_tokens=10,
                        keep_tokens=3000, keep_min=2)
        # Every tool result in the tail still has its assistant call in the tail.
        seen_ids = set()
        for m in messages:
            if m.get("role") == "assistant":
                seen_ids |= {tc.get("id") for tc in m.get("tool_calls") or []}
            elif m.get("role") == "tool":
                self.assertIn(m.get("tool_call_id"), seen_ids)

    def test_long_transcript_is_chunked_and_merged(self):
        messages = self.history(60)
        calls = []

        def summarize(system, user):
            calls.append((system, user))
            if "partial summaries" in system:
                return "MERGED SUMMARY"
            return "part summary"

        stats = compact.compact(messages, summarize, trigger_tokens=10,
                                keep_tokens=100, keep_min=2,
                                chunk_chars=600, max_chunks=4)
        self.assertIsNotNone(stats)
        self.assertGreater(len(calls), 2)          # several parts + merge
        self.assertIn("MERGED SUMMARY", messages[0]["content"])

    def test_summary_is_capped(self):
        messages = self.history(20)
        stats = compact.compact(messages, lambda s, u: "Z" * 20000,
                                trigger_tokens=10, keep_tokens=100, keep_min=2,
                                max_summary_chars=1500)
        self.assertIsNotNone(stats)
        self.assertLessEqual(stats["summary_chars"], 1500)

    def test_previous_summary_is_carried_forward(self):
        messages = self.history(8)
        compact.compact(messages, lambda s, u: "SUMMARY-1: metric.hpp exists.",
                        trigger_tokens=None, keep_tokens=100, keep_min=2)
        self.assertIn("SUMMARY-1", messages[0]["content"])

        for _ in range(8):
            messages.append(msg("assistant", "more work " + "y" * 300))
            messages.append(msg("tool", "output " + "z" * 300, tool_name="run_shell",
                                tool_call_id="later"))
        seen = []

        def summarize(system, user):
            seen.append(user)
            return "SUMMARY-2"

        stats = compact.compact(messages, summarize, trigger_tokens=None,
                                keep_tokens=100, keep_min=2)
        self.assertIsNotNone(stats)
        self.assertTrue(any("Summary so far" in u and "SUMMARY-1" in u for u in seen))
        self.assertIn("SUMMARY-2", messages[0]["content"])

    def test_failed_recompaction_keeps_the_earlier_summary(self):
        messages = self.history(8)
        compact.compact(messages, lambda s, u: "FIRST: metric.hpp has g_munu.",
                        trigger_tokens=None, keep_tokens=100, keep_min=2)
        for _ in range(8):
            messages.append(msg("assistant", "more " + "y" * 300))
            messages.append(msg("tool", "out " + "z" * 300, tool_name="run_shell",
                                tool_call_id="later"))

        def broken(system, user):
            raise RuntimeError("provider down")

        stats = compact.compact(messages, broken, trigger_tokens=None,
                                keep_tokens=100, keep_min=2)
        self.assertIsNotNone(stats)
        self.assertTrue(stats["fallback"])
        self.assertIn("FIRST: metric.hpp", messages[0]["content"])

    def test_max_tail_tokens_caps_a_huge_tail(self):
        messages = [msg("user", "build it"), msg("assistant", "starting")]
        for i in range(8):
            messages.append(msg("assistant", "", tool_calls=[tool_call("read_file", f"c{i}")]))
            messages.append(msg("tool", "R" * 8000, tool_name="read_file",
                                tool_call_id=f"c{i}"))
        stats = compact.compact(messages, lambda s, u: "SUM", trigger_tokens=None,
                                keep_tokens=10000, keep_min=4, max_tail_tokens=600)
        self.assertIsNotNone(stats)
        self.assertLess(stats["after"], 1200)      # summary + a tail that fits the cap

    def test_digest_keeps_goal_paths_and_errors(self):
        messages = [
            msg("user", "Build the parser in src/parser.c"),
            msg("assistant", "", tool_calls=[tool_call("write_file", "a",
                                                       path="src/parser.c")]),
            msg("tool", "Written src/parser.c", tool_name="write_file", tool_call_id="a"),
            msg("assistant", "", tool_calls=[tool_call("run_shell", "b", command="make")]),
            msg("tool", "gcc: undefined reference to `parse_token'\n" + "noise " * 1200,
                tool_name="run_shell", tool_call_id="b"),
        ]
        for i in range(4):
            messages.append(msg("assistant", "", tool_calls=[tool_call("run_shell", f"c{i}",
                                                                       command="make")]))
            messages.append(msg("tool", "ok\n" + "noise " * 400, tool_name="run_shell",
                                tool_call_id=f"c{i}"))
        messages.append(msg("assistant", "still working on the parser"))
        stats = compact.compact(messages, lambda s, u: "   ", trigger_tokens=None,
                                keep_tokens=200, keep_min=2, max_summary_chars=3000)
        self.assertIsNotNone(stats)
        self.assertTrue(stats["fallback"])
        note = messages[0]["content"]
        self.assertIn("deterministic digest", note)
        self.assertIn("Build the parser", note)
        self.assertIn("src/parser.c", note)
        self.assertIn("undefined reference", note)


if __name__ == "__main__":
    unittest.main()
