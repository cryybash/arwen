import json
import unittest

from parsing import detect_degeneration, extract_tool_calls

KNOWN = {"read_file", "write_file", "run_shell"}


class ExtractTest(unittest.TestCase):
    def test_canonical_fence(self):
        text = 'Sure.\n```tool\n{"tool": "read_file", "args": {"path": "x.py"}}\n```'
        calls = extract_tool_calls(text, KNOWN)
        self.assertEqual(calls, [{"tool": "read_file", "args": {"path": "x.py"}}])

    def test_openai_style_object(self):
        text = '{"name": "run_shell", "arguments": {"command": "ls"}}'
        self.assertEqual(extract_tool_calls(text, KNOWN),
                         [{"tool": "run_shell", "args": {"command": "ls"}}])

    def test_function_tag(self):
        text = '<function=read_file>{"path": "y.md"}</function>'
        self.assertEqual(extract_tool_calls(text, KNOWN),
                         [{"tool": "read_file", "args": {"path": "y.md"}}])

    def test_unknown_tool_ignored(self):
        text = '```tool\n{"tool": "rm_rf", "args": {}}\n```'
        self.assertEqual(extract_tool_calls(text, KNOWN), [])

    def test_duplicates_removed(self):
        text = ('```tool\n{"tool": "read_file", "args": {"path": "a"}}\n```\n'
                '```tool\n{"tool": "read_file", "args": {"path": "a"}}\n```')
        self.assertEqual(len(extract_tool_calls(text, KNOWN)), 1)

    def test_nested_json_survives(self):
        call = {"tool": "write_file", "args": {"path": "a", "content": 'x = {"k": 1}\n'}}
        text = f"```tool\n{json.dumps(call)}\n```"
        calls = extract_tool_calls(text, KNOWN)
        self.assertEqual(calls[0]["args"]["content"], 'x = {"k": 1}\n')

    def test_several_calls_in_one_message(self):
        text = ('```tool\n{"tool": "read_file", "args": {"path": "a"}}\n```\n'
                '```tool\n{"tool": "run_shell", "args": {"command": "ls"}}\n```')
        self.assertEqual(len(extract_tool_calls(text, KNOWN)), 2)


class DegenerationTest(unittest.TestCase):
    def test_healthy_text_passes(self):
        text = "This is a fine answer. It has sentences. Each ends with a period. " * 30
        self.assertFalse(detect_degeneration(text))

    def test_word_chain_detected(self):
        text = "sure sure sure sure sure sure sure sure sure sure " * 40
        self.assertTrue(detect_degeneration(text))

    def test_open_fence_not_flagged(self):
        text = "```tool\n" + "a b c d e f g h " * 200
        self.assertFalse(detect_degeneration(text))


if __name__ == "__main__":
    unittest.main()
