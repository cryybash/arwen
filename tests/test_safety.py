import tempfile
import unittest
from pathlib import Path

from safety import Safety, is_protected, redact

REPO = Path(__file__).resolve().parent.parent


class RedactTest(unittest.TestCase):
    def test_private_key(self):
        text = "-----BEGIN RSA PRIVATE KEY-----\nabc\n-----END RSA PRIVATE KEY-----"
        self.assertNotIn("abc", redact(text))

    def test_assignment(self):
        text = "API_KEY = supersecret123 don't leak"
        out = redact(text)
        self.assertNotIn("supersecret123", out)
        self.assertIn("[REDACTED:secret]", out)

    def test_github_token(self):
        token = "ghp_" + "a" * 40
        out = redact(f"token: {token}")
        self.assertNotIn(token, out)
        self.assertIn("[REDACTED:", out)

    def test_plain_text_untouched(self):
        self.assertEqual(redact("hello world, x = 1"), "hello world, x = 1")


class ProtectedTest(unittest.TestCase):
    def test_own_repo_is_protected(self):
        self.assertTrue(is_protected(REPO / "arwen.py"))
        self.assertFalse(is_protected(Path("/tmp") / "elsewhere.py"))


class SafetyCheckTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name).resolve() / "proj"
        self.root.mkdir()
        self.s = Safety([self.root])

    def tearDown(self):
        self.tmp.cleanup()

    def test_normal_read_write_allowed(self):
        f = self.root / "code.py"
        f.write_text("x = 1")
        self.assertEqual(self.s.check("chat", "read_file", {"path": str(f)})[0], "allow")
        self.assertEqual(self.s.check("chat", "write_file", {"path": str(f)})[0], "allow")
        self.assertEqual(self.s.check("chat", "run_shell", {"command": "ls"})[0], "allow")

    def test_dangerous_shell_confirmed(self):
        for cmd in ("rm -rf /", "sudo make me a sandwich", "dd if=/dev/zero of=x",
                    "pip install requests", "git push --force origin main"):
            verdict, reason = self.s.check("chat", "run_shell", {"command": cmd})
            self.assertEqual(verdict, "confirm", cmd)

    def test_dangerous_python_confirmed(self):
        verdict, _ = self.s.check("chat", "run_python", {"code": "import subprocess; subprocess.run('ls')"})
        self.assertEqual(verdict, "confirm")

    def test_plan_mode_blocks_writes_and_exec(self):
        self.assertEqual(self.s.check("plan", "write_file", {"path": "x"})[0], "blocked")
        self.assertEqual(self.s.check("plan", "edit_file", {"path": "x"})[0], "blocked")
        self.assertEqual(self.s.check("plan", "run_shell", {"command": "ls"})[0], "blocked")
        # reads and web stay available
        self.assertEqual(self.s.check("plan", "read_file", {"path": str(self.root / "x")})[0], "allow")
        self.assertEqual(self.s.check("plan", "web_search", {"query": "q"})[0], "allow")

    def test_sensitive_path_confirmed(self):
        verdict, _ = self.s.check("chat", "read_file", {"path": str(Path.home() / ".ssh" / "id_rsa")})
        self.assertEqual(verdict, "confirm")
        verdict, _ = self.s.check("chat", "write_file", {"path": str(self.root / ".env")})
        self.assertEqual(verdict, "confirm")

    def test_outside_root_confirmed(self):
        verdict, _ = self.s.check("chat", "write_file", {"path": "/tmp/arwen-elsewhere.txt"})
        self.assertEqual(verdict, "confirm")

    def test_own_source_confirmed(self):
        verdict, reason = self.s.check("chat", "edit_file", {"path": str(REPO / "arwen.py")})
        self.assertEqual(verdict, "confirm")
        self.assertIn("own source", reason)

    def test_command_mentioning_own_source_confirmed(self):
        verdict, _ = self.s.check("chat", "run_shell", {"command": f"sed -i s/a/b/ {REPO / 'tools.py'}"})
        self.assertEqual(verdict, "confirm")

    def test_web_and_plan_tools_always_allowed(self):
        self.assertEqual(self.s.check("plan", "web_fetch", {"url": "https://x"})[0], "allow")
        self.assertEqual(self.s.check("chat", "update_plan", {"steps": []})[0], "allow")


class AutoModeTest(unittest.TestCase):
    """Auto mode removes friction, not the hard safety floor."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name).resolve() / "proj"
        self.root.mkdir()
        self.s = Safety([self.root])

    def tearDown(self):
        self.tmp.cleanup()

    def test_ordinary_dangerous_commands_are_auto_approved(self):
        for cmd in ("rm -rf build", "pip install requests", "git reset --hard HEAD",
                    "chmod -R 755 .", "mkdir -p out"):
            verdict, _ = self.s.check("auto", "run_shell", {"command": cmd})
            self.assertEqual(verdict, "allow", cmd)

    def test_outside_root_write_is_auto_approved(self):
        verdict, _ = self.s.check("auto", "write_file", {"path": "/tmp/arwen-auto-ok.txt"})
        self.assertEqual(verdict, "allow")

    def test_catastrophic_commands_still_confirm(self):
        for cmd in ("rm -rf /", "rm -rf ~", "rm -rf /*", "mkfs.ext4 /dev/sdb1",
                    "dd if=/dev/zero of=/dev/sda", "shutdown -h now", "reboot",
                    "iptables -F", "systemctl poweroff"):
            verdict, _ = self.s.check("auto", "run_shell", {"command": cmd})
            self.assertEqual(verdict, "confirm", cmd)

    def test_system_paths_still_confirm(self):
        for cmd in ("rm -rf /etc/passwd", "rm -rf /usr/lib", "rm -rf /home"):
            verdict, _ = self.s.check("auto", "run_shell", {"command": cmd})
            self.assertEqual(verdict, "confirm", cmd)
        # a user's own subdirectory is ordinary project work
        self.assertEqual(self.s.check("auto", "run_shell",
                                      {"command": "rm -rf /home/user/build"})[0], "allow")
        # opaque Python naming a system path is not auto-approved
        self.assertEqual(self.s.check("auto", "run_python",
                                      {"code": "import os; os.remove('/etc/passwd')"})[0],
                         "confirm")
        self.assertEqual(self.s.check("auto", "run_python", {"code": "print(2 + 2)"})[0], "allow")
        self.assertEqual(self.s.check("auto", "run_python",
                                      {"code": "print('/etc/os-release')"})[0], "allow")

    def test_sensitive_files_still_confirm(self):
        verdict, _ = self.s.check("auto", "read_file",
                                  {"path": str(Path.home() / ".ssh" / "id_rsa")})
        self.assertEqual(verdict, "confirm")
        verdict, _ = self.s.check("auto", "write_file", {"path": str(self.root / ".env")})
        self.assertEqual(verdict, "confirm")

    def test_own_source_still_needs_the_typed_grant(self):
        self.assertEqual(self.s.check("auto", "edit_file", {"path": str(REPO / "arwen.py")})[0],
                         "confirm")
        self.s.grant_selfedit("auto-mode work", "abc")
        self.assertEqual(self.s.check("auto", "edit_file", {"path": str(REPO / "arwen.py")})[0],
                         "allow")

    def test_plan_still_blocks_in_auto(self):
        # auto is its own mode; it must not become a plan-mode escape hatch
        self.assertEqual(self.s.check("plan", "write_file", {"path": "x"})[0], "blocked")


class SelfEditGrantTest(unittest.TestCase):
    """The /selfedit grant: user-typed only, scoped, revocable — and the
    test-suite gate that keeps Arwen honest about her own guardrails."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name).resolve() / "proj"
        self.root.mkdir()
        self.s = Safety([self.root])

    def tearDown(self):
        self.tmp.cleanup()

    def test_own_source_confirms_without_grant(self):
        verdict, reason = self.s.check("chat", "edit_file", {"path": str(REPO / "arwen.py")})
        self.assertEqual(verdict, "confirm")
        self.assertIn("/selfedit", reason)

    def test_grant_allows_own_source_writes(self):
        self.s.grant_selfedit("improve the parser", "abc123")
        for tool in ("edit_file", "write_file"):
            verdict, _ = self.s.check("chat", tool, {"path": str(REPO / "parsing.py")})
            self.assertEqual(verdict, "allow", tool)

    def test_grant_allows_commands_touching_own_source(self):
        self.s.grant_selfedit("run tests", "abc123")
        verdict, _ = self.s.check("chat", "run_shell",
                                  {"command": f"cd {REPO} && venv/bin/python -m unittest discover tests"})
        self.assertEqual(verdict, "allow")

    def test_revocation_restores_confirmation(self):
        self.s.grant_selfedit("x", "abc")
        self.assertEqual(self.s.check("chat", "edit_file", {"path": str(REPO / "arwen.py")})[0], "allow")
        self.assertTrue(self.s.revoke_selfedit())
        verdict, reason = self.s.check("chat", "edit_file", {"path": str(REPO / "arwen.py")})
        self.assertEqual(verdict, "confirm")
        # revoking again is a no-op
        self.assertFalse(self.s.revoke_selfedit())

    def test_dangerous_commands_still_confirm_under_grant(self):
        self.s.grant_selfedit("x", "abc")
        self.assertEqual(self.s.check("chat", "run_shell", {"command": "rm -rf /"})[0], "confirm")
        self.assertEqual(self.s.check("chat", "run_shell", {"command": "git reset --hard HEAD"})[0], "confirm")

    def test_plan_mode_blocks_even_under_grant(self):
        self.s.grant_selfedit("x", "abc")
        self.assertEqual(self.s.check("plan", "write_file", {"path": str(REPO / "arwen.py")})[0], "blocked")
        self.assertEqual(self.s.check("plan", "run_shell", {"command": "ls"})[0], "blocked")

    def test_outside_root_and_sensitive_still_guarded_under_grant(self):
        self.s.grant_selfedit("x", "abc")
        self.assertEqual(self.s.check("chat", "write_file", {"path": "/tmp/arwen-grant-outside.txt"})[0],
                         "confirm")
        self.assertEqual(self.s.check("chat", "read_file",
                                      {"path": str(Path.home() / ".ssh" / "id_rsa")})[0], "confirm")


if __name__ == "__main__":
    unittest.main()
