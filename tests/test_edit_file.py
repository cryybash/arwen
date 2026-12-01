import tempfile
import unittest
from pathlib import Path

import tools

SRC = "class A:\n    def f(self):\n        x = 1\n        return x\n\n    def g(self):\n        return 2\n"


class EditFileTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        tools.PROJECT_DIR = self.tmp.name
        self.f = Path(self.tmp.name) / "m.py"
        self.f.write_text(SRC)

    def tearDown(self):
        self.tmp.cleanup()

    def test_exact(self):
        self.assertIn("Edited", tools.edit_file("m.py", "return 2", "return 3"))
        self.assertIn("return 3", self.f.read_text())

    def test_whitespace_tolerant_reindents(self):
        out = tools.edit_file("m.py", "def f(self):\n    x = 1", "def f(self):\n    x = 5")
        self.assertIn("ignoring whitespace", out)
        self.assertIn("        x = 5\n", self.f.read_text())

    def test_multi_edit_is_all_or_nothing(self):
        out = tools.edit_file("m.py", edits=[{"old_text": "x = 1", "new_text": "x = 9"},
                                             {"old_text": "not there", "new_text": "y"}])
        self.assertIn("edit 2 of 2", out)
        self.assertEqual(self.f.read_text(), SRC)
        tools.edit_file("m.py", edits=[{"old_text": "x = 1", "new_text": "x = 9"}, {"old_text": "return 2", "new_text": "return 3"}])
        self.assertIn("x = 9", self.f.read_text())
        self.assertIn("return 3", self.f.read_text())

    def test_ambiguous_and_missing(self):
        self.f.write_text("a = 1\na = 1\n")
        self.assertIn("matches 2 locations", tools.edit_file("m.py", "a = 1", "b"))
        self.assertIn("Closest text", tools.edit_file("m.py", "a = 2", "b"))


if __name__ == "__main__":
    unittest.main()
