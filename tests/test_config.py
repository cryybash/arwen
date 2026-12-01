import json
import os
import tempfile
import unittest
from pathlib import Path

import requests

# Isolate config before importing the arwen modules under test.
_TMP = tempfile.mkdtemp(prefix="arwen-test-cfg-")
os.environ["ARWEN_CONFIG_DIR"] = str(Path(_TMP) / "cfg")
os.environ.pop("ARWEN_MODEL", None)
os.environ.pop("ARWEN_THINK", None)

import config


class ConfigTest(unittest.TestCase):
    def setUp(self):
        for f in Path(_TMP, "cfg").glob("*.json"):
            f.unlink()

    def test_defaults(self):
        cfg = config.load()
        self.assertEqual(cfg["model"], config.DEFAULT_MODEL)
        self.assertEqual(cfg["think"], "high")
        self.assertEqual(cfg["router_url"], "http://localhost:20128")
        self.assertEqual(cfg["num_ctx"], 20480)

    def test_env_overrides(self):
        os.environ["ARWEN_MODEL"] = "ollama:testmodel"
        os.environ["ARWEN_THINK"] = "low"
        try:
            cfg = config.load()
            self.assertEqual(cfg["model"], "ollama:testmodel")
            self.assertEqual(cfg["think"], "low")
        finally:
            del os.environ["ARWEN_MODEL"]
            del os.environ["ARWEN_THINK"]

    def test_compaction_env_overrides(self):
        os.environ["ARWEN_AUTO_COMPACT"] = "off"
        os.environ["ARWEN_COMPACT_AT"] = "0.4"
        os.environ["ARWEN_MAX_TOOL_ROUNDS"] = "150"
        try:
            cfg = config.load()
            self.assertFalse(cfg["auto_compact"])
            self.assertEqual(cfg["compact_at"], 0.4)
            self.assertEqual(cfg["max_tool_rounds"], 150)
        finally:
            del os.environ["ARWEN_AUTO_COMPACT"]
            del os.environ["ARWEN_COMPACT_AT"]
            del os.environ["ARWEN_MAX_TOOL_ROUNDS"]

    def test_save_is_owner_only_and_roundtrips(self):
        cfg = config.load()
        cfg["model"] = "ollama:other"
        path = config.save(cfg)
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        self.assertEqual(config.load()["model"], "ollama:other")

    def test_own_address_collapses_to_localhost(self):
        # Shared config: the Tailscale/LAN address of the Ollama host should
        # become a plain localhost call when Arwen runs on that host.
        old = config._own_hosts
        os.environ.pop("ARWEN_OLLAMA_URL", None)
        config._own_hosts = {"localhost", "127.0.0.1", "::1", "0.0.0.0",
                             "workstation", "100.1.2.3"}
        try:
            config.save(dict(config.DEFAULTS, ollama_url="http://100.1.2.3:11434"))
            self.assertEqual(config.load()["ollama_url"], "http://localhost:11434")
            config.save(dict(config.DEFAULTS, ollama_url="http://workstation:11434"))
            self.assertEqual(config.load()["ollama_url"], "http://localhost:11434")
            # A genuinely remote box is left alone.
            config.save(dict(config.DEFAULTS, ollama_url="http://100.9.9.9:11434"))
            self.assertEqual(config.load()["ollama_url"], "http://100.9.9.9:11434")
            # An explicit env override naming this host resolves locally too...
            os.environ["ARWEN_OLLAMA_URL"] = "http://100.1.2.3:11434"
            self.assertEqual(config.load()["ollama_url"], "http://localhost:11434")
            # ...but a remote env override is still honored.
            os.environ["ARWEN_OLLAMA_URL"] = "http://100.9.9.9:11434"
            self.assertEqual(config.load()["ollama_url"], "http://100.9.9.9:11434")
        finally:
            os.environ.pop("ARWEN_OLLAMA_URL", None)
            config._own_hosts = old

    def test_parse_model(self):
        self.assertEqual(config.parse_model("ollama:qwen3:14b"), ("ollama", "qwen3:14b"))
        self.assertEqual(config.parse_model("9router:claude-x"), ("9router", "claude-x"))
        self.assertEqual(config.parse_model("qwen3:14b"), ("ollama", "qwen3:14b"))
        self.assertEqual(config.format_model(*config.parse_model("9router:a:b")), "9router:a:b")


if __name__ == "__main__":
    unittest.main()
