"""Tests for wake_daemon.py — the doorbell. Pure-logic only: terminal
detection and the repl_running pgrep filter (the mic loop is live hardware)."""

import unittest
from unittest import mock

import wake_daemon


class TerminalPick(unittest.TestCase):
    def test_kitty_preferred(self):
        with mock.patch.object(wake_daemon.shutil, "which", lambda n: n == "kitty"):
            self.assertEqual(wake_daemon.terminal_launch_cmd(), ["kitty"])

    def test_alacritty_fallback(self):
        with mock.patch.object(wake_daemon.shutil, "which", lambda n: n == "alacritty"):
            self.assertEqual(wake_daemon.terminal_launch_cmd(), ["alacritty", "-e"])

    def test_no_terminal(self):
        with mock.patch.object(wake_daemon.shutil, "which", lambda n: None):
            self.assertIsNone(wake_daemon.terminal_launch_cmd())


class ReplRunning(unittest.TestCase):
    def _run(self, stdout=""):
        ret = mock.Mock()
        ret.stdout = stdout
        with mock.patch.object(wake_daemon.subprocess, "run", return_value=ret):
            return wake_daemon.repl_running()

    def test_interactive_repl_counts(self):
        self.assertTrue(self._run("1234 /usr/bin/python /home/x/arwen.py\n"))

    def test_headless_task_does_not_count(self):
        self.assertFalse(self._run("1234 python arwen.py --task fix the bug\n"))

    def test_empty_means_not_running(self):
        self.assertFalse(self._run(""))


class StandDown(unittest.TestCase):
    """The doorbell must hand the mic over within ~a poll when a REPL starts —
    holding it a whole cycle left F9 and the REPL's own wake mode deaf."""

    def test_yields_when_repl_appears(self):
        import threading, time
        calls = {"n": 0}

        def check():
            calls["n"] += 1
            return calls["n"] >= 2
        t0 = time.monotonic()
        hit = wake_daemon.wait_or_yield(threading.Event(), 30, poll_s=0.02, repl_check=check)
        self.assertFalse(hit)
        self.assertLess(time.monotonic() - t0, 1.0)

    def test_wake_word_wins(self):
        import threading
        ev = threading.Event()
        ev.set()
        self.assertTrue(wake_daemon.wait_or_yield(ev, 30, poll_s=0.02, repl_check=lambda: False))

    def test_cycle_ends_quietly(self):
        import threading
        self.assertFalse(wake_daemon.wait_or_yield(threading.Event(), 0.05, poll_s=0.01,
                                                   repl_check=lambda: False))


if __name__ == "__main__":
    unittest.main()
