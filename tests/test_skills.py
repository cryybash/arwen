import os
import tempfile
import unittest
from pathlib import Path

_TMP = tempfile.mkdtemp(prefix="arwen-test-sk-")
os.environ["ARWEN_CONFIG_DIR"] = str(Path(_TMP) / "cfg")

import skills

SKILL_MD = """---
name: test-skill
description: A test skill for the suite.
---

# Test protocol

1. Do the thing.
"""


class SkillsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.workdir = self.tmp.name
        # isolated user dir is empty between tests
        for f in skills.user_dir().glob("*"):
            f.unlink() if f.is_file() else None

    def tearDown(self):
        self.tmp.cleanup()

    def test_builtins_load(self):
        loaded = skills.load_all(self.workdir)
        for name in ("commit", "debug", "review", "research"):
            self.assertIn(name, loaded, f"missing builtin {name}")
            self.assertEqual(loaded[name].source, "builtin")
            self.assertFalse(loaded[name].removable)

    def test_instructions_return_protocol(self):
        text = skills.instructions("commit", self.workdir)
        self.assertIn("Commit protocol", text)
        self.assertIn("git status", text)

    def test_unknown_skill_lists_available(self):
        text = skills.instructions("nope", self.workdir)
        self.assertIn("no skill named", text.lower())

    def test_project_shadows_user_shadows_builtin(self):
        udir = skills.user_dir()
        udir.mkdir(parents=True, exist_ok=True)
        (udir / "commit.md").write_text(
            "---\nname: commit\ndescription: my custom commit flow\n---\nCUSTOM BODY")
        loaded = skills.load_all(self.workdir)
        self.assertEqual(loaded["commit"].source, "user")
        self.assertIn("CUSTOM BODY", loaded["commit"].instructions)

        pdir = Path(self.workdir) / ".arwen" / "skills"
        pdir.mkdir(parents=True, exist_ok=True)
        (pdir / "commit.md").write_text(
            "---\nname: commit\ndescription: project override\n---\nPROJECT BODY")
        loaded = skills.load_all(self.workdir)
        self.assertEqual(loaded["commit"].source, "project")
        self.assertIn("PROJECT BODY", loaded["commit"].instructions)

    def test_import_from_local_path(self):
        src = Path(self.tmpdir_file())
        out = skills.import_skill(str(src))
        self.assertIn("Imported", out)
        loaded = skills.load_all(self.workdir)
        # frontmatter name wins over the filename
        self.assertIn("test-skill", loaded)
        self.assertEqual(loaded["test-skill"].source, "user")

    def tmpdir_file(self):
        f = Path(self.tmp.name) / "importme.md"
        f.write_text(SKILL_MD)
        return f

    def test_import_missing_path_is_honest(self):
        out = skills.import_skill("/nonexistent/thing.md")
        self.assertIn("Error", out)

    def test_remove_only_user_skills(self):
        udir = skills.user_dir()
        udir.mkdir(parents=True, exist_ok=True)
        (udir / "disposable.md").write_text(
            "---\nname: disposable\ndescription: temp\n---\nBYE")
        self.assertIn("Removed", skills.remove_skill("disposable", self.workdir))
        out = skills.remove_skill("commit", self.workdir)   # builtin
        self.assertIn("built-in", out)

    def test_frontmatter_optional(self):
        udir = skills.user_dir()
        udir.mkdir(parents=True, exist_ok=True)
        (udir / "bare.md").write_text("# Just a body\nDo stuff.\n")
        loaded = skills.load_all(self.workdir)
        self.assertEqual(loaded["bare"].name, "bare")
        self.assertIn("Just a body", loaded["bare"].description)


if __name__ == "__main__":
    unittest.main()
