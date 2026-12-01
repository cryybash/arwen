import os
import tempfile
import unittest
from pathlib import Path

_TMP = tempfile.mkdtemp(prefix="arwen-test-mem-")
os.environ["ARWEN_CONFIG_DIR"] = str(Path(_TMP) / "cfg")

import memory


class MemoryTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.workdir = self.tmp.name
        # clean the isolated user memory between tests
        um = memory.user_memory_path()
        if um.exists():
            um.unlink()

    def tearDown(self):
        self.tmp.cleanup()

    def test_remember_and_recall_user_scope(self):
        memory.remember("The user prefers fish shell", scope="user", workdir=self.workdir)
        out = memory.recall("fish shell", workdir=self.workdir)
        self.assertIn("fish shell", out)

    def test_remember_project_scope_writes_arwen_md(self):
        memory.remember("Auth uses JWT tokens", scope="project", workdir=self.workdir)
        p = Path(self.workdir) / "ARWEN.md"
        self.assertTrue(p.exists())
        self.assertIn("JWT", p.read_text())
        self.assertIn("JWT", memory.recall("JWT", workdir=self.workdir))

    def test_secrets_redacted_before_storage(self):
        out = memory.remember("API_KEY = sk-supersecretvalue1234567890", scope="user", workdir=self.workdir)
        self.assertNotIn("supersecret", out)
        stored = memory.user_memory_path().read_text()
        self.assertNotIn("supersecret", stored)

    def test_user_memory_owner_only(self):
        memory.remember("fact one", scope="user", workdir=self.workdir)
        self.assertEqual(memory.user_memory_path().stat().st_mode & 0o777, 0o600)

    def test_startup_context_reads_project_memory(self):
        p = Path(self.workdir) / "ARWEN.md"
        p.write_text("# Project\nUses PostgreSQL 16 and FastAPI.")
        ctx = memory.startup_context(self.workdir)
        self.assertIn("PostgreSQL", ctx["project"])

    def test_recall_no_match_is_honest(self):
        out = memory.recall("nothing matches this zzz", workdir=self.workdir)
        self.assertIn("No memory matches", out)


if __name__ == "__main__":
    unittest.main()
