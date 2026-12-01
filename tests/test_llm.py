import json
import os
import tempfile
import unittest
from pathlib import Path

import requests

# Isolate config before importing the modules under test.
_TMP = tempfile.mkdtemp(prefix="arwen-test-llm-")
os.environ["ARWEN_CONFIG_DIR"] = str(Path(_TMP) / "cfg")
for var in ("ARWEN_MODEL", "ARWEN_THINK", "ARWEN_OLLAMA_URL",
            "ARWEN_9ROUTER_URL", "ARWEN_9ROUTER_KEY", "ARWEN_NUM_CTX"):
    os.environ.pop(var, None)

import config
import llm

REAL_REQUESTS = requests


class FakeResponse:
    def __init__(self, lines=None, status=200):
        self._lines = lines or []
        self.status_code = status

    @property
    def text(self):
        if self._lines and isinstance(self._lines[0], bytes):
            return b"".join(self._lines).decode("utf-8", errors="replace")
        return "".join(str(l) for l in self._lines)

    def raise_for_status(self):
        if self.status_code >= 400:
            raise REAL_REQUESTS.HTTPError(f"{self.status_code} error", response=self)

    def json(self):
        return json.loads(self._lines[0]) if self._lines else {}

    def iter_lines(self):
        yield from self._lines

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class FakeRequests:
    """Scripted stand-in for the requests module inside llm.py.

    handlers: list of (match_url, callable(payload, headers) -> FakeResponse)
    — or an Exception instance in place of the callable, which is raised
    when that endpoint is hit.
    """

    # llm.py's `except requests.X` clauses must keep working:
    ConnectionError = REAL_REQUESTS.ConnectionError
    HTTPError = REAL_REQUESTS.HTTPError
    Timeout = REAL_REQUESTS.Timeout

    def __init__(self, handlers):
        self.handlers = handlers
        self.calls = []          # (url, payload, headers)

    def _match(self, url, payload, headers):
        self.calls.append((url, payload, headers))
        for pattern, handler in self.handlers:
            if pattern in url:
                if isinstance(handler, Exception):
                    raise handler
                out = handler(payload, headers)
                if isinstance(out, Exception):
                    raise out
                return out
        raise RuntimeError(f"no fake handler for {url}")

    def post(self, url, json=None, stream=False, timeout=None, headers=None):
        return self._match(url, json, headers)

    def get(self, url, timeout=None, headers=None):
        return self._match(url, None, headers)


def ollama_reply(content="", tool_calls=None, caps=None):
    """Handler for /api/chat: NDJSON stream. caps: None → model has tools."""
    def handler(payload, headers):
        msg = {"content": content}
        if tool_calls:
            msg["tool_calls"] = [{"function": {"name": n, "arguments": a}} for n, a in tool_calls]
        lines = [json.dumps({"message": msg, "done": False}).encode(),
                 json.dumps({"message": {}, "done": True,
                             "prompt_eval_count": 11, "eval_count": 7}).encode()]
        return FakeResponse(lines)
    return handler


def ollama_show(caps):
    def handler(payload, headers):
        return FakeResponse([json.dumps({"capabilities": caps}).encode()])
    return handler


def sse_reply(content="", tool_calls=None, reasoning_chunks=None):
    """Handler for /v1/chat/completions: SSE stream. reasoning_chunks model
    DeepSeek-style reasoning_content deltas."""
    def handler(payload, headers):
        chunks = []
        for piece in (reasoning_chunks or []):
            chunks.append({"choices": [{"delta": {"reasoning_content": piece}}]})
        if content:
            for piece in (content[i:i + 3] for i in range(0, len(content), 3)):
                chunks.append({"choices": [{"delta": {"content": piece}}]})
        for idx, (name, args, cid) in enumerate(tool_calls or []):
            arg_str = json.dumps(args)
            chunks.append({"choices": [{"delta": {"tool_calls": [
                {"index": idx, "id": cid, "function": {"name": name, "arguments": arg_str}}]}}]})
        chunks.append({"choices": [{"delta": {}}], "usage": {"prompt_tokens": 13, "completion_tokens": 5}})
        lines = [f"data: {json.dumps(c)}".encode() for c in chunks] + [b"data: [DONE]"]
        return FakeResponse(lines)
    return handler


class LLMTestBase(unittest.TestCase):
    def setUp(self):
        llm._caps_cache.clear()
        self._real = llm.requests

    def tearDown(self):
        llm.requests = self._real
        llm._caps_cache.clear()

    def install(self, handlers):
        llm.requests = FakeRequests(handlers)


class OllamaNativeTest(LLMTestBase):
    def test_stream_content_and_tool_calls(self):
        self.install([("/api/show", ollama_show(["tools", "thinking"])),
                      ("/api/chat", ollama_reply("Hello", tool_calls=[("read_file", {"path": "x.py"})]))])
        result = llm.chat([{"role": "user", "content": "hi"}], "sys",
                          model=("ollama", "native-m1"), think="high")
        self.assertEqual(result["content"], "Hello")
        self.assertEqual(result["tool_calls"], [{"tool": "read_file", "args": {"path": "x.py"}}])
        self.assertEqual(result["usage"]["prompt"], 11)

    def test_think_flag_and_keep_alive(self):
        self.install([("/api/show", ollama_show(["tools", "thinking"])),
                      ("/api/chat", ollama_reply("ok"))])
        llm.chat([{"role": "user", "content": "hi"}], "sys", model=("ollama", "native-m2"), think="high")
        first = llm.requests.calls[1][1]
        self.assertTrue(first["think"])
        self.assertEqual(first["keep_alive"], "30m")

        llm.chat([{"role": "user", "content": "hi"}], "sys", model=("ollama", "native-m2"), think="off")
        second = llm.requests.calls[2][1]   # caps cached: no extra /api/show
        self.assertNotIn("think", second)

    def test_thinking_budget_scales_with_level(self):
        self.install([("/api/show", ollama_show(["tools", "thinking"])),
                      ("/api/chat", ollama_reply("ok"))])
        llm.chat([{"role": "user", "content": "hi"}], "sys", model=("ollama", "native-m3"), think="low")
        low = llm.requests.calls[1][1]["options"]["num_predict"]
        llm.chat([{"role": "user", "content": "hi"}], "sys", model=("ollama", "native-m3"), think="high")
        high = llm.requests.calls[2][1]["options"]["num_predict"]
        self.assertGreater(high, low)
        # Qwen recipe: no repeat penalty, presence penalty instead
        self.assertEqual(llm.requests.calls[2][1]["options"]["repeat_penalty"], 1.0)
        self.assertGreater(llm.requests.calls[2][1]["options"]["presence_penalty"], 0)

    def test_prompt_plus_prediction_fits_the_window(self):
        # The prompt may grow to the compaction trigger; the prediction budget
        # must fit in what remains, or the request overflows num_ctx and comes
        # back empty (the old "model summary failed" / empty-reply loop).
        old = os.environ.get("ARWEN_NUM_CTX")
        os.environ["ARWEN_NUM_CTX"] = "8192"
        try:
            caps = {"tools": True, "thinking": True}
            self.assertEqual(config.load()["num_ctx"], 8192)
            trigger = int(8192 * config.load()["compact_at"])
            for think in ("off", "low", "medium", "high"):
                opts = llm._options_for(caps, think)
                self.assertGreaterEqual(opts["num_ctx"] - opts["num_predict"], trigger,
                                        think)
        finally:
            if old is None:
                os.environ.pop("ARWEN_NUM_CTX", None)
            else:
                os.environ["ARWEN_NUM_CTX"] = old

    def test_message_conversion_roundtrip(self):
        self.install([("/api/show", ollama_show(["tools"])),
                      ("/api/chat", ollama_reply("done"))])
        history = [
            {"role": "user", "content": "read x"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"name": "read_file", "arguments": {"path": "x"}, "id": "call_0"}]},
            {"role": "tool", "content": "contents of x", "tool_name": "read_file", "tool_call_id": "call_0"},
        ]
        llm.chat(history, "sys", model=("ollama", "native-m4"), think="off")
        sent = llm.requests.calls[1][1]["messages"]
        self.assertEqual(sent[2]["tool_calls"][0]["function"]["name"], "read_file")
        self.assertEqual(sent[3]["role"], "tool")
        self.assertEqual(sent[3]["tool_name"], "read_file")


class OllamaPromptModeTest(LLMTestBase):
    def test_fenced_tool_call_extracted(self):
        self.install([("/api/show", ollama_show([])),
                      ("/api/chat", ollama_reply(
                          '```tool\n{"tool": "run_shell", "args": {"command": "ls"}}\n```'))])
        result = llm.chat([{"role": "user", "content": "list files"}], "sys",
                          model=("ollama", "prompt-m1"), think="off",
                          tool_names={"run_shell", "read_file"})
        self.assertEqual(result["tool_calls"], [{"tool": "run_shell", "args": {"command": "ls"}}])
        # no tools schema sent, tight sampling profile
        payload = llm.requests.calls[1][1]
        self.assertNotIn("tools", payload)
        self.assertEqual(payload["options"]["repeat_penalty"], 1.3)


class RouterTest(LLMTestBase):
    def setUp(self):
        super().setUp()
        config.save({**config.load(), "router_key": "test-key", "router_url": "http://localhost:20128"})

    def test_sse_stream_and_tool_fragments(self):
        self.install([("/v1/chat/completions", sse_reply(
            "Hi there", tool_calls=[("read_file", {"path": "y"}, "call_7")]))])
        result = llm.chat([{"role": "user", "content": "hi"}], "sys",
                          model=("9router", "some-model"), think="high")
        self.assertEqual(result["content"], "Hi there")
        self.assertEqual(result["tool_calls"], [{"tool": "read_file", "args": {"path": "y"}}])
        self.assertEqual(result["raw_tool_calls"][0]["id"], "call_7")

    def test_reasoning_deltas_do_not_leak_into_content(self):
        self.install([("/v1/chat/completions", sse_reply(
            "The answer is 4.", reasoning_chunks=["thinking hard", "still thinking"]))])
        saw_thinking = []
        result = llm.chat([{"role": "user", "content": "2+2"}], "sys",
                          model=("9router", "m"), think="high",
                          on_thinking=lambda: saw_thinking.append(1))
        self.assertEqual(result["content"], "The answer is 4.")
        self.assertEqual(saw_thinking, [1])   # indicator fired once, not per chunk

    def test_openai_history_format(self):
        self.install([("/v1/chat/completions", sse_reply("ok"))])
        history = [
            {"role": "user", "content": "go"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"name": "web_search", "arguments": {"query": "q"}, "id": "call_9"}]},
            {"role": "tool", "content": "results", "tool_name": "web_search", "tool_call_id": "call_9"},
        ]
        llm.chat(history, "sys", model=("9router", "m"), think="off")
        url, payload, headers = llm.requests.calls[0]
        self.assertEqual(headers["Authorization"], "Bearer test-key")
        self.assertEqual(payload["messages"][2]["tool_calls"][0]["id"], "call_9")
        self.assertEqual(payload["messages"][3]["tool_call_id"], "call_9")
        self.assertEqual(payload["messages"][3]["role"], "tool")

    def test_missing_key_raises(self):
        cfg = config.load()
        cfg["router_key"] = ""
        config.save(cfg)
        self.install([("/v1/chat/completions", sse_reply("ok"))])
        with self.assertRaises(llm.LLMError):
            llm.chat([{"role": "user", "content": "hi"}], "sys", model=("9router", "m"))

    def test_http_error_carries_upstream_detail(self):
        cfg = config.load()
        cfg["router_key"] = "test-key"
        config.save(cfg)
        body = json.dumps({"error": {"message":
            "[glm/glm-5.3-flash] [429]: Insufficient balance or no resource package. Please recharge."}})
        resp = FakeResponse([body.encode()], status=503)
        self.install([("/v1/chat/completions", lambda payload, headers: resp)])
        with self.assertRaises(llm.LLMError) as ctx:
            llm.chat([{"role": "user", "content": "hi"}], "sys", model=("9router", "m"))
        self.assertIn("Insufficient balance", str(ctx.exception))
        self.assertIn("503", str(ctx.exception))

    def test_dead_router_falls_back_to_local(self):
        cfg = config.load()
        cfg["router_key"] = "test-key"
        config.save(cfg)
        notices = []
        llm.notice = notices.append
        try:
            self.install([
                ("/api/show", ollama_show(["tools", "thinking"])),
                ("/v1/chat/completions", REAL_REQUESTS.ConnectionError("refused")),
                ("/api/chat", ollama_reply("local answer")),
            ])
            result = llm.chat_with_fallback([{"role": "user", "content": "hi"}], "sys",
                                            model=("9router", "dead-model"), think="high")
            self.assertEqual(result["content"], "local answer")
            self.assertEqual(result["model"], llm.DEFAULT_MODEL)
            self.assertEqual(result["fallback_from"], ("9router", "dead-model"))
            self.assertTrue(notices)
        finally:
            llm.notice = lambda text: print(text)

    def test_local_failure_raises_without_fallback(self):
        self.install([("/api/show", ollama_show(["tools"])),
                      ("/api/chat", REAL_REQUESTS.ConnectionError("ollama down"))])
        with self.assertRaises(llm.LLMError):
            llm.chat([{"role": "user", "content": "hi"}], "sys", model=llm.DEFAULT_MODEL)


class ModelAvailableTest(LLMTestBase):
    """llm.model_available: a bare id matches :latest, an empty id is no model,
    an unreachable Ollama is no model, and 9router needs a key."""

    def tearDown(self):
        super().tearDown()
        cfg = config.load()
        cfg["router_key"] = ""
        config.save(cfg)

    def test_installed_model_and_bare_id(self):
        self.install([("/api/tags", lambda p, h: FakeResponse([
            json.dumps({"models": [{"name": "qwen3:14b"}]}).encode()]))])
        self.assertTrue(llm.model_available(("ollama", "qwen3:14b")))
        self.assertTrue(llm.model_available(("ollama", "qwen3")))
        self.assertFalse(llm.model_available(("ollama", "other")))

    def test_no_model_id(self):
        self.install([("/api/tags", lambda p, h: FakeResponse([
            json.dumps({"models": [{"name": "x"}]}).encode()]))])
        self.assertFalse(llm.model_available(("ollama", "")))

    def test_unreachable_or_empty_ollama(self):
        self.install([("/api/tags", REAL_REQUESTS.ConnectionError("refused"))])
        self.assertFalse(llm.model_available(("ollama", "qwen3")))
        self.install([("/api/tags", lambda p, h: FakeResponse([
            json.dumps({"models": []}).encode()]))])
        self.assertFalse(llm.model_available(("ollama", "qwen3")))

    def test_router_needs_a_key(self):
        cfg = config.load()
        cfg["router_key"] = ""
        config.save(cfg)
        self.assertFalse(llm.model_available(("9router", "x")))
        cfg["router_key"] = "k"
        config.save(cfg)
        self.assertTrue(llm.model_available(("9router", "x")))


if __name__ == "__main__":
    unittest.main()
