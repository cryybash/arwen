import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import tools


class EditFileTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "f.txt"

    def tearDown(self):
        self.tmp.cleanup()

    def test_success(self):
        self.path.write_text("alpha\nbeta\n")
        out = tools.edit_file(str(self.path), "beta", "gamma")
        self.assertIn("Edited", out)
        self.assertEqual(self.path.read_text(), "alpha\ngamma\n")

    def test_not_found(self):
        self.path.write_text("alpha\n")
        out = tools.edit_file(str(self.path), "zeta", "x")
        self.assertIn("not found", out)
        self.assertEqual(self.path.read_text(), "alpha\n")

    def test_multiple_matches(self):
        self.path.write_text("x\nx\n")
        out = tools.edit_file(str(self.path), "x", "y")
        self.assertIn("matches 2 locations", out)
        self.assertEqual(self.path.read_text(), "x\nx\n")


if __name__ == "__main__":
    unittest.main()
