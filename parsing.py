"""Prompt-mode tool-call parsing and the degeneration guard.

Models without native tool support (e.g. abliterated quants) emit tool calls as
text. Small models drift between syntaxes, so several formats are accepted:

  * the canonical ```tool fenced JSON block,
  * <function=NAME>{...}</function> tags,
  * OpenAI-style {"name", "arguments"} objects,
  * bare JSON that names a known tool.

detect_degeneration() catches abliterated models spiralling into
word-association chains so the stream can be stopped and trimmed.
"""

import json
import re

_FENCE_RE = re.compile(r"```(?:tool|json)?\s*\n(.*?)\n```", re.DOTALL)
_TOOLCALL_TAG_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_FUNCTION_TAG_RE = re.compile(r"<function\s*=\s*([a-zA-Z0-9_]+)\s*>(.*?)</function>", re.DOTALL)


def iter_json_objects(s: str):
    """Yield balanced {...} JSON object substrings, respecting strings/escapes."""
    depth = 0
    start = None
    in_str = False
    esc = False
    quote = ""
    for i, ch in enumerate(s):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == quote:
                in_str = False
            continue
        if ch in ('"', "'"):
            in_str = True
            quote = ch
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start is not None:
                    yield s[start:i + 1]
                    start = None


def normalize_call(raw, tag_name: str | None = None) -> dict | None:
    """Normalize a parsed object into {'tool': name, 'args': {...}}."""
    if not isinstance(raw, dict):
        return None
    name = raw.get("tool") or raw.get("name") or raw.get("function")
    args = raw.get("args")
    if args is None:
        args = raw.get("arguments")
    if args is None:
        args = raw.get("parameters")

    # <function=NAME> form: tag names the tool unless the body already does.
    if name is None and tag_name and tag_name != "tool":
        name = tag_name
    if name is None:
        return None

    if args is None:
        args = {k: v for k, v in raw.items()
                if k not in ("tool", "name", "function", "args", "arguments", "parameters")}
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            args = {}
    if not isinstance(args, dict):
        args = {}
    return {"tool": str(name), "args": args}


def extract_tool_calls(text: str, known: set[str]) -> list[dict]:
    """Extract tool calls naming a known tool from model text, in several tolerated formats."""
    calls: list[dict] = []
    seen = set()

    def add(call: dict | None):
        if not call or call["tool"] not in known:
            return
        key = (call["tool"], json.dumps(call["args"], sort_keys=True, default=str))
        if key not in seen:
            seen.add(key)
            calls.append(call)

    for m in _FUNCTION_TAG_RE.finditer(text):
        tag = m.group(1)
        body = m.group(2) or ""
        objs = list(iter_json_objects(body))
        if objs:
            for obj in objs:
                try:
                    add(normalize_call(json.loads(obj), tag_name=tag))
                except Exception:
                    continue
        else:
            add(normalize_call({}, tag_name=tag))

    for m in _FENCE_RE.finditer(text):
        for obj in iter_json_objects(m.group(1)):
            try:
                add(normalize_call(json.loads(obj)))
            except Exception:
                continue

    for m in _TOOLCALL_TAG_RE.finditer(text):
        for obj in iter_json_objects(m.group(1)):
            try:
                add(normalize_call(json.loads(obj)))
            except Exception:
                continue

    if not calls:
        for obj in iter_json_objects(text):
            try:
                data = json.loads(obj)
            except Exception:
                continue
            add(normalize_call(data))

    return calls


def detect_degeneration(text: str, window: int = 600) -> bool:
    """True when the tail has lost sentence structure (abliterated quants spiral into word chains)."""
    if len(text) < window:
        return False
    tail = text[-window:]
    if text.count("```") % 2 == 1:
        return False
    tail_lines = tail.split("\n")
    table_chars = sum(len(l) for l in tail_lines if l.strip().startswith("|"))
    if table_chars > len(tail) * 0.5:
        return False
    structure_marks = sum(1 for c in tail if c in ".!?\n|")
    if structure_marks < 3:
        return True
    words = tail.split()
    if len(words) > 80:
        punctuated = sum(1 for w in words if w and w[-1] in ".,;:!?)|")
        if punctuated < 4:
            return True
    return False
