"""Tests for gpu.py — the VRAM guard. All sources are faked: no GPU required."""

import unittest

import gpu


def fake_nvidia(used: int, total: int):
    return lambda: (used, total)


class NvidiaVram(unittest.TestCase):
    def test_parses_csv(self):
        class R:
            stdout = " 879, 16303\n"
        used, total = gpu.nvidia_vram_mib(runner=lambda *a, **k: R())
        self.assertEqual((used, total), (879, 16303))

    def test_no_gpu_is_negative(self):
        def boom(*a, **k):
            raise OSError("no nvidia-smi")
        self.assertEqual(gpu.nvidia_vram_mib(runner=boom), (-1, -1))


class OllamaVram(unittest.TestCase):
    def test_sums_size_vram(self):
        def fetch(url):
            self.assertIn("/api/ps", url)
            return {"models": [{"size_vram": 2 * 1024**3}, {"size_vram": 512 * 1024**2}]}
        self.assertEqual(gpu.ollama_vram_mib(fetch=fetch), 2560)

    def test_failure_is_zero_not_negative(self):
        def fetch(url):
            raise OSError("down")
        self.assertEqual(gpu.ollama_vram_mib(fetch=fetch), 0)


class CanLoad(unittest.TestCase):
    def test_plenty_free(self):
        b = gpu.GpuBudget(nvidia=fake_nvidia(4000, 16384), ollama=lambda: 0)
        ok, reason = b.can_load()
        self.assertTrue(ok)
        self.assertIn("free", reason)

    def test_refuses_when_tight_and_reports_ollama(self):
        b = gpu.GpuBudget(nvidia=fake_nvidia(13000, 16384), ollama=lambda: 8000)
        ok, reason = b.can_load()
        self.assertFalse(ok)
        self.assertIn("Ollama holds 8000 MiB", reason)

    def test_refuses_without_gpu(self):
        b = gpu.GpuBudget(nvidia=fake_nvidia(-1, -1), ollama=lambda: 0)
        ok, reason = b.can_load()
        self.assertFalse(ok)
        self.assertIn("no NVIDIA GPU", reason)

    def test_custom_need(self):
        b = gpu.GpuBudget(need_mib=1024, nvidia=fake_nvidia(15000, 16384), ollama=lambda: 0)
        ok, _ = b.can_load()
        self.assertTrue(ok)
        ok, _ = b.can_load(2048)     # a bigger ask against the same card
        self.assertFalse(ok)

    def test_require_raises_vram_error(self):
        b = gpu.GpuBudget(nvidia=fake_nvidia(16000, 16384), ollama=lambda: 0)
        with self.assertRaises(gpu.VramError):
            b.require()


if __name__ == "__main__":
    unittest.main()
