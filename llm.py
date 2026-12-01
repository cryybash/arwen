"""LLM providers for Arwen: local Ollama (default & fallback) + 9router.

Two providers, one interface:

  * ollama  — local models via /api/chat. Native tool-calling models get a
              real JSON tool schema; models without tool support fall back to
              prompt mode (fenced ```tool blocks, parsed by parsing.py).
  * 9router — any OpenAI-compatible gateway (/v1/chat/completions + /v1/models
              with a Bearer API key). Opt-in via /model after /9router setup.

The local model qwen36-35b-a3b-heretic is the permanent default: if a router
model fails (dead key, refused connection, provider error), chat_with_fallback
reruns the turn on it automatically.
"""

import json

import requests

import config
from parsing import extract_tool_calls, detect_degeneration

DEFAULT_MODEL = ("ollama", config.DEFAULT_MODEL_ID)

# UI hook: arwen.py replaces this to print provider notices through rich.
notice = lambda text: print(text)

# Capability cache: {(provider, id): {"tools": bool, "thinking": bool}}
_caps_cache: dict = {}


class LLMError(Exception):
    """A provider-level failure. If the failing model isn't the local default,
    chat_with_fallback will retry on the default."""


# ---------------------------------------------------------------------------
# Capabilities & model listing
# ---------------------------------------------------------------------------
def capabilities(model: tuple[str, str]) -> dict:
    provider, mid = model
    key = (provider, mid)
    if key in _caps_cache:
        return _caps_cache[key]
    caps = {"tools": False, "thinking": False}
    if provider == "ollama":
        try:
            r = requests.post(f"{config.load()['ollama_url']}/api/show", json={"model": mid}, timeout=15)
            r.raise_for_status()
            model_caps = r.json().get("capabilities", []) or []
            caps["tools"] = "tools" in model_caps
            caps["thinking"] = "thinking" in model_caps
        except Exception:
            pass
    else:
        # OpenAI-compatible gateways all speak native tool calling.
        caps = {"tools": True, "thinking": False}
    _caps_cache[key] = caps
    return caps


def model_available(model: tuple[str, str]) -> bool:
    """Whether this model can run right now (never raises).

    An empty id means "no model"; an Ollama model must be installed (a bare id
    matches Ollama's implicit ``:latest``); a 9router model needs a key.
    """
    provider, mid = model
    if not mid:
        return False
    cfg = config.load()
    if provider != "ollama":
        return bool(cfg.get("router_key"))
    try:
        r = requests.get(f"{cfg['ollama_url']}/api/tags", timeout=5)
        r.raise_for_status()
        names = [m.get("name", "") for m in r.json().get("models", [])]
    except Exception:
        return False
    for name in names:
        if name == mid:
            return True
        if ":" not in mid and name.split(":")[0] == mid:
            return True
    return False


def list_models() -> tuple[list, str | None]:
    """All models from both pools: ([(provider, id), ...], router_note)."""
    cfg = config.load()
    models: list = []
    # Ollama
    try:
        r = requests.get(f"{cfg['ollama_url']}/api/tags", timeout=5)
        r.raise_for_status()
        models += [("ollama", m["name"]) for m in r.json().get("models", [])]
    except Exception:
        pass
    # 9router
    note = None
    if cfg["router_key"]:
        try:
            r = requests.get(f"{cfg['router_url']}/v1/models",
                             headers=_router_headers(cfg), timeout=10)
            r.raise_for_status()
            models += [("9router", m["id"]) for m in r.json().get("data", [])]
        except Exception as e:
            note = f"9router unreachable ({_short_error(e)}) — models hidden until it responds."
    else:
        note = "9router not connected — use /9router to add your API key."
    return models, note


def _router_headers(cfg: dict) -> dict:
    return {"Authorization": f"Bearer {cfg['router_key']}"}


def _short_error(e: Exception) -> str:
    s = str(e)
    return s[:120] if len(s) > 120 else s


def _http_error_detail(e: Exception) -> str:
    """Best-effort: pull the upstream error message out of a failed response body."""
    try:
        raw = e.response.text
        return _parse_error_body(raw)
    except Exception:
        return ""


def _parse_error_body(raw: str) -> str:
    """Extract a human-readable message from an API error body (JSON or plain)."""
    try:
        data = json.loads(raw)
        err = data.get("error")
        if isinstance(err, dict):
            msg = err.get("message") or err.get("code")
        else:
            msg = err
        if isinstance(msg, str) and msg.strip():
            return msg.strip()[:300]
    except (ValueError, AttributeError):
        pass
    return (raw or "").strip()[:300]


# ---------------------------------------------------------------------------
# Generation options
# ---------------------------------------------------------------------------
# Thinking budget per reasoning level: how much room (tokens) the model gets
# for chain-of-thought + answer. The 35B MoE only activates ~3B params per
# token, so generous budgets cost little wall-time and buy deep reasoning.
_NUM_PREDICT = {"off": 4096, "low": 6144, "medium": 8192, "high": 16384}


def _options_for(caps: dict, think: str = "medium") -> dict:
    """Ollama sampling profiles.

    Thinking/tool models get the Qwen3-family recipe: temp 0.6, top_p 0.95,
    top_k 20, NO repeat penalty (it degrades chain-of-thought on quantized
    Qwen) — a mild presence_penalty handles repetition instead. The thinking
    budget scales with the /think level.

    Prompt-mode (abliterated) quants keep the tight profile that keeps them
    coherent.
    """
    cfg = config.load()
    num_ctx = cfg["num_ctx"]
    if caps["tools"]:
        # Cap the budget so prompt + prediction always fit the context window.
        # The prompt may legitimately grow to the compaction trigger, so the
        # prediction budget is what remains above it. Without this a 20k window
        # could carry an 11k prompt plus a 14k thinking budget, overflow, and
        # come back empty or context-shifted.
        try:
            frac = float(cfg.get("compact_at", 0.55))
        except (TypeError, ValueError):
            frac = 0.55
        frac = min(max(frac, 0.30), 0.95)
        ceiling = max(1024, num_ctx - int(num_ctx * frac) - 512)
        budget = (min(_NUM_PREDICT.get(think, 8192), ceiling)
                  if caps["thinking"] else min(4096, ceiling))
        return {
            "num_ctx": num_ctx,
            "num_predict": budget,
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "repeat_penalty": 1.0,
            "presence_penalty": 0.8,
        }
    return {
        "num_ctx": min(num_ctx, 16384),
        "num_predict": 2048,
        "temperature": 0.1,
        "top_p": 0.8,
        "top_k": 15,
        "repeat_penalty": 1.3,
        "repeat_last_n": 256,
    }


# ---------------------------------------------------------------------------
# Message format conversion (neutral → provider)
# ---------------------------------------------------------------------------
# Neutral history format (what arwen.py keeps):
#   {"role": "user"|"assistant", "content": str}
#   assistant may carry "tool_calls": [{"name": str, "arguments": dict, "id": str}]
#   {"role": "tool", "content": str, "tool_name": str, "tool_call_id": str}

def _to_ollama(messages: list[dict], system: str) -> list[dict]:
    out = [{"role": "system", "content": system}]
    for m in messages:
        role = m.get("role")
        if role == "assistant":
            msg = {"role": "assistant", "content": m.get("content", "")}
            if m.get("tool_calls"):
                msg["tool_calls"] = [
                    {"function": {"name": tc["name"], "arguments": tc.get("arguments") or {}}}
                    for tc in m["tool_calls"]
                ]
            out.append(msg)
        elif role == "tool":
            out.append({"role": "tool", "content": m.get("content", ""),
                        "tool_name": m.get("tool_name", "")})
        else:
            out.append({"role": role, "content": m.get("content", "")})
    return out


def _to_openai(messages: list[dict], system: str) -> list[dict]:
    out = [{"role": "system", "content": system}]
    for m in messages:
        if m.get("role") == "assistant":
            msg = {"role": "assistant", "content": m.get("content", "")}
            if m.get("tool_calls"):
                msg["tool_calls"] = [
                    {"id": tc.get("id") or f"call_{i}", "type": "function",
                     "function": {"name": tc["name"],
                                  "arguments": json.dumps(tc.get("arguments") or {})}}
                    for i, tc in enumerate(m["tool_calls"])
                ]
            out.append(msg)
        elif m.get("role") == "tool":
            out.append({"role": "tool", "tool_call_id": m.get("tool_call_id") or "call_0",
                        "content": m.get("content", "")})
        else:
            out.append({"role": m.get("role"), "content": m.get("content", "")})
    return out


def _norm_ollama_calls(raw: list) -> list[dict]:
    """Ollama tool_calls → neutral [{'name', 'arguments', 'id'}]."""
    norm = []
    for i, tc in enumerate(raw or []):
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function", {}) if isinstance(tc.get("function"), dict) else {}
        name = fn.get("name")
        if not name:
            continue
        args = fn.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                args = {}
        norm.append({"name": name, "arguments": args or {}, "id": tc.get("id") or f"call_{i}"})
    return norm


class _OpenAIToolAccumulator:
    """Accumulates streamed OpenAI tool_call fragments (indexed deltas)."""

    def __init__(self):
        self.slots: dict[int, dict] = {}

    def add(self, deltas: list) -> None:
        for tc in deltas or []:
            if not isinstance(tc, dict):
                continue
            idx = tc.get("index", 0) or 0
            slot = self.slots.setdefault(idx, {"id": None, "name": "", "arguments": ""})
            if tc.get("id"):
                slot["id"] = tc["id"]
            fn = tc.get("function") or {}
            if fn.get("name") and fn["name"] not in slot["name"]:
                slot["name"] += fn["name"]
            slot["arguments"] += fn.get("arguments", "") or ""

    def result(self) -> list[dict]:
        out = []
        for idx in sorted(self.slots):
            slot = self.slots[idx]
            if not slot["name"]:
                continue
            try:
                args = json.loads(slot["arguments"]) if slot["arguments"] else {}
            except Exception:
                args = {}
            out.append({"name": slot["name"], "arguments": args or {},
                        "id": slot["id"] or f"call_{idx}"})
        return out


# ---------------------------------------------------------------------------
# One LLM turn
# ---------------------------------------------------------------------------
def chat(messages: list[dict], system: str, *, model: tuple[str, str] | None = None,
         think: str = "medium", tools_schema: list | None = None,
         tool_names: set[str] | None = None, on_token=None, on_thinking=None) -> dict:
    """One turn. Returns:
      {"content": str,
       "tool_calls": [{"tool", "args"}],
       "raw_tool_calls": [{"name", "arguments", "id"}],
       "usage": {"prompt": int, "eval": int, "llm_calls": 1},
       "model": (provider, id)}

    Raises LLMError when the provider fails (caller may fall back).
    """
    provider, mid = model or _current_model()
    if provider == "ollama":
        return _chat_ollama(messages, system, mid, think, tools_schema,
                            tool_names, on_token, on_thinking)
    return _chat_router(messages, system, mid, tools_schema, on_token, on_thinking)


def _current_model() -> tuple[str, str]:
    return config.parse_model(config.load()["model"])


def _chat_ollama(messages, system, mid, think, tools_schema, tool_names,
                 on_token, on_thinking) -> dict:
    cfg = config.load()
    caps = capabilities(("ollama", mid))
    native = caps["tools"]
    options = _options_for(caps, think)

    payload = {
        "model": mid,
        "messages": _to_ollama(messages, system),
        "stream": True,
        "options": options,
        "keep_alive": cfg.get("keep_alive", "30m"),
    }
    if caps["thinking"] and think != "off":
        payload["think"] = True
    if native:
        payload["tools"] = tools_schema or []

    response_text = ""
    raw_tool_calls: list = []
    thinking_started = False
    thinking_done = False
    degen_checks = 0
    usage = {"prompt": 0, "eval": 0, "llm_calls": 0}

    try:
        with requests.post(f"{cfg['ollama_url']}/api/chat", json=payload,
                            stream=True, timeout=600) as r:
            # Read the error body while the connection is still open —
            # after the `with` exits, the body is gone.
            if r.status_code >= 400:
                detail = _parse_error_body(r.text)
                raise LLMError(f"Ollama HTTP {r.status_code}" +
                               (f": {detail}" if detail else ""))
            for line in r.iter_lines():
                if not line:
                    continue
                try:
                    chunk = json.loads(line)
                except json.JSONDecodeError:
                    continue
                msg = chunk.get("message", {})

                if msg.get("thinking"):
                    if not thinking_started:
                        thinking_started = True
                        if on_thinking:
                            on_thinking()
                    continue

                for tc in msg.get("tool_calls", []) or []:
                    raw_tool_calls.append(tc)

                token = msg.get("content", "")
                if token:
                    if thinking_started and not thinking_done:
                        thinking_done = True
                    response_text += token
                    if on_token:
                        on_token(token)

                    # Degeneration guard only for prompt-mode (abliterated) models
                    if not native:
                        degen_checks += len(token)
                        if degen_checks >= 100:
                            degen_checks = 0
                            if detect_degeneration(response_text):
                                notice("[yellow]⚠ Output was degenerating — stopped early.[/yellow]")
                                for i in range(len(response_text) - 1,
                                               max(0, len(response_text) - 400), -1):
                                    if response_text[i] in ".!?\n":
                                        response_text = response_text[:i + 1]
                                        break
                                break

                if chunk.get("done"):
                    usage = {"prompt": chunk.get("prompt_eval_count", 0) or 0,
                             "eval": chunk.get("eval_count", 0) or 0, "llm_calls": 1}
                    break
    except requests.ConnectionError as e:
        raise LLMError(f"Ollama connection failed ({_short_error(e)})")
    except requests.HTTPError as e:
        detail = _http_error_detail(e)
        raise LLMError(f"Ollama HTTP error: {e}" + (f" — {detail}" if detail else ""))
    except requests.Timeout:
        raise LLMError("Ollama timed out after 600s")

    if native:
        raw = _norm_ollama_calls(raw_tool_calls)
        tool_calls = [{"tool": c["name"], "args": c["arguments"]} for c in raw]
    else:
        raw = []
        tool_calls = extract_tool_calls(response_text, tool_names or set())
        # keep neutral shape for history reconstruction in prompt mode
        raw = [{"name": c["tool"], "arguments": c["args"], "id": f"call_{i}"}
               for i, c in enumerate(tool_calls)]

    return {"content": response_text, "tool_calls": tool_calls, "raw_tool_calls": raw,
            "usage": usage, "model": ("ollama", mid)}


def _chat_router(messages, system, mid, tools_schema, on_token, on_thinking) -> dict:
    cfg = config.load()
    if not cfg["router_key"]:
        raise LLMError("9router API key is not set — connect it with /9router key <your-key>.")

    payload = {
        "model": mid,
        "messages": _to_openai(messages, system),
        "stream": True,
        "temperature": 0.6,
    }
    if tools_schema:
        payload["tools"] = tools_schema

    acc = _OpenAIToolAccumulator()
    response_text = ""
    thinking_started = False
    usage = {"prompt": 0, "eval": 0, "llm_calls": 0}

    try:
        with requests.post(f"{cfg['router_url']}/v1/chat/completions", json=payload,
                            headers=_router_headers(cfg), stream=True, timeout=300) as r:
            # Read the error body while the connection is still open —
            # after the `with` exits, the body is gone.
            if r.status_code >= 400:
                detail = _parse_error_body(r.text)
                hint = " — check your API key with /9router key" if r.status_code in (401, 403) else ""
                raise LLMError(f"9router HTTP {r.status_code}{hint}" +
                               (f": {detail}" if detail else ""))
            for line in r.iter_lines():
                if not line:
                    continue
                text = line.decode("utf-8", errors="replace").strip()
                if not text.startswith("data:"):
                    continue
                data = text[len("data:"):].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    continue

                if isinstance(chunk.get("usage"), dict):
                    usage = {"prompt": chunk["usage"].get("prompt_tokens", 0) or 0,
                             "eval": chunk["usage"].get("completion_tokens", 0) or 0,
                             "llm_calls": 1}

                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                acc.add(delta.get("tool_calls"))
                # Some OpenAI-compat models stream reasoning separately
                # (DeepSeek-style reasoning_content / reasoning deltas).
                if delta.get("reasoning_content") or delta.get("reasoning"):
                    if on_thinking and not thinking_started:
                        thinking_started = True
                        on_thinking()
                    continue
                token = delta.get("content") or ""
                if token:
                    response_text += token
                    if on_token:
                        on_token(token)
    except requests.ConnectionError as e:
        raise LLMError(f"9router connection failed ({_short_error(e)})")
    except requests.HTTPError as e:
        code = e.response.status_code if e.response is not None else "?"
        detail = _http_error_detail(e)
        hint = " — check your API key with /9router key" if code in (401, 403) else ""
        if detail:
            raise LLMError(f"9router HTTP {code}: {detail}{hint}")
        raise LLMError(f"9router HTTP {code}{hint}")
    except requests.Timeout:
        raise LLMError("9router timed out after 300s")

    raw = acc.result()
    tool_calls = [{"tool": c["name"], "args": c["arguments"]} for c in raw]
    usage["llm_calls"] = 1
    return {"content": response_text, "tool_calls": tool_calls, "raw_tool_calls": raw,
            "usage": usage, "model": ("9router", mid)}


# ---------------------------------------------------------------------------
# Fallback — the local 35B is the model of record
# ---------------------------------------------------------------------------
def chat_with_fallback(messages: list[dict], system: str, **kwargs) -> dict:
    """chat() with automatic fallback: if a non-default model fails, retry the
    whole turn on the local default and tell the user why."""
    try:
        return chat(messages, system, **kwargs)
    except LLMError as e:
        model = kwargs.get("model") or _current_model()
        if model == DEFAULT_MODEL:
            raise
        notice(f"[yellow]↩ {e}[/yellow]")
        notice(f"[yellow]Falling back to the local default: {config.format_model(*DEFAULT_MODEL)}[/yellow]")
        result = chat(messages, system, **{**kwargs, "model": DEFAULT_MODEL})
        result["fallback_from"] = model
        return result
