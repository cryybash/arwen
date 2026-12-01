"""Conversation compaction for long agent turns.

A 20k-token window fills quickly when every tool round carries file contents,
test output and shell logs. Instead of dropping the oldest messages and losing
the thread, this module replaces the older part of the conversation with a
model-written handoff summary and keeps the most recent exchanges verbatim —
the same idea as Claude Code's auto-compact.

Design rules:
  * A tool call and its results are never split: the retained tail always starts
    at a user message or an assistant message without tool calls, so both the
    Ollama and OpenAI providers keep a valid message sequence.
  * The summary is written by the model and asks for exact paths, commands,
    results, errors and remaining work — facts the next turn needs.
  * If the model cannot summarize (provider down, empty reply), a deterministic
    digest of the transcript is used instead. Compaction must never be the thing
    that ends a task.
  * Pure logic: the caller passes a `summarize(system, user) -> str` callable,
    so this module is testable without a model or network.
"""

from __future__ import annotations

import json
import re

# The summary is injected as a normal user message, so it works identically for
# native-tool and prompt-mode models and survives /save + /load.
COMPACTION_HEADER = (
    "[Context compaction — earlier conversation summarized so the task can continue]"
)
COMPACTION_FOOTER = (
    "[End of compaction summary — the recent messages follow. Continue the task "
    "from here; do not repeat work already completed.]"
)

SUMMARY_SYSTEM = """You are the context compactor for Arwen, a coding agent. The transcript below is older work from a live session. Write a dense handoff summary that lets the agent continue without seeing the transcript.

Use short markdown headings and bullets. Include:
- **Goal and constraints** — what the user actually asked for, including exact requirements and preferences.
- **Work done** — files read, created or edited (exact paths) and what changed in them.
- **Commands and results** — commands/tests run and their outcome (pass/fail counts, error text).
- **Decisions** — choices made and why; approaches tried that did not work.
- **Key facts** — APIs, versions, symbols, numbers, error messages discovered.
- **Open problems and next steps** — what still needs doing and the current plan.

Preserve exact file paths, function names, commands, test names and error text. Do not invent anything. Omit small talk, greetings and repeated output. Aim for 500-800 words; dense is better than complete."""

MERGE_SYSTEM = """You are the context compactor for Arwen, a coding agent. Below are partial summaries of consecutive parts of an older conversation, in order. Merge them into one dense handoff summary with the same headings: goal and constraints, work done (exact paths), commands and results, decisions, key facts, open problems and next steps. Keep every exact path, command, symbol and error message. Do not invent anything. Aim for 500-800 words."""


# ---------------------------------------------------------------------------
# Sizing
# ---------------------------------------------------------------------------
def estimate_tokens(messages: list[dict]) -> int:
    """Cheap, provider-independent size estimate (~4 chars per token)."""
    total = 0
    for m in messages:
        total += len(str(m.get("content") or "")) // 4
        for tc in m.get("tool_calls") or []:
            total += len(str(tc.get("name") or "")) // 4
            total += len(str(tc.get("arguments") or "")) // 4
    return total


def _clip(text: str, limit: int) -> str:
    """Trim to at most `limit` chars, keeping the head and the tail.

    The marker is counted inside the limit so repeated passes over the same
    message are idempotent (no marker pile-up, no endless shrinking).
    """
    text = str(text)
    if len(text) <= limit:
        return text
    omitted = len(text) - limit
    marker = f"\n[... {omitted} chars omitted ...]\n"
    keep = max(0, limit - len(marker))
    head = keep * 2 // 3
    tail = keep - head
    return text[:head] + marker + (text[-tail:] if tail else "")


def cap_oversized(messages: list[dict], *, soft_limit: int = 8000,
                  hard_limit: int = 32000, protect_last: int = 6) -> int:
    """Bound individual messages so one huge tool result can't own the window.

    Recent messages (the last `protect_last`) only get the larger hard limit;
    older ones are trimmed to `soft_limit`. Returns how many messages changed.
    """
    changed = 0
    n = len(messages)
    for i, m in enumerate(messages):
        content = m.get("content")
        if not isinstance(content, str):
            continue
        limit = hard_limit if i >= n - protect_last else soft_limit
        if len(content) > limit:
            m["content"] = _clip(content, limit)
            changed += 1
    return changed


# ---------------------------------------------------------------------------
# Retained-tail boundary
# ---------------------------------------------------------------------------
def _is_safe_start(messages: list[dict], i: int) -> bool:
    """Can the retained tail start at index i without orphaning a tool result?

    A tail may start on a user message, an assistant message, or an assistant
    tool-call message — but never on a `tool` result, whose call would be left
    behind in the summarized part.
    """
    if i >= len(messages):
        return True
    if i <= 0:
        return True
    return messages[i].get("role") != "tool"


def safe_cut(messages: list[dict], keep_tokens: int, keep_min: int = 4,
             max_tail_tokens: int | None = None) -> int:
    """Index where the retained tail starts.

    Walk back from the end until the tail reaches `keep_tokens`, always keeping
    at least `keep_min` messages, then settle on a boundary that does not start
    on a tool result. `max_tail_tokens` is a hard ceiling: when the newest
    messages are so large that the tail would still own the window, more of them
    move into the summary rather than leaving no room to work.
    """
    if not messages:
        return 0
    total = 0
    cut = len(messages)
    while cut > 0:
        t = estimate_tokens([messages[cut - 1]])
        if total + t > keep_tokens and len(messages) - cut >= keep_min:
            break
        total += t
        cut -= 1

    # Never start the tail on a tool result.
    while cut < len(messages) and not _is_safe_start(messages, cut):
        cut += 1
    if cut >= len(messages):
        # No safe boundary after the cut: step back to the nearest one so the
        # retained tail is not empty (a tool result always follows its call).
        cut = len(messages) - 1
        while cut > 0 and not _is_safe_start(messages, cut):
            cut -= 1

    # If that skipped past the minimum, walk back to an earlier safe boundary
    # that still keeps at least `keep_min` messages.
    if len(messages) - cut < keep_min:
        i = max(0, len(messages) - keep_min)
        while i > 0 and not _is_safe_start(messages, i):
            i -= 1
        cut = min(cut, i)

    # Hard ceiling: the tail may not exceed this even when keep_min forced it.
    if max_tail_tokens:
        while cut < len(messages) - 1 and estimate_tokens(messages[cut:]) > max_tail_tokens:
            nxt = cut + 1
            while nxt < len(messages) and not _is_safe_start(messages, nxt):
                nxt += 1
            if nxt >= len(messages):
                break          # the last call/result pair is the smallest valid tail
            cut = nxt

    return max(0, min(cut, len(messages)))


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
def render(messages: list[dict], per_message: int = 4000) -> str:
    """A readable transcript for the summarizer (not the raw provider format)."""
    out: list[str] = []
    for m in messages:
        role = m.get("role")
        content = str(m.get("content") or "")
        if role == "tool":
            name = m.get("tool_name") or "tool"
            out.append(f"[{name} result]\n{_clip(content, per_message)}")
            continue
        if role == "assistant":
            parts: list[str] = []
            if content.strip():
                parts.append(_clip(content, per_message))
            for tc in m.get("tool_calls") or []:
                try:
                    args = json.dumps(tc.get("arguments") or {}, ensure_ascii=False,
                                      sort_keys=True)
                except (TypeError, ValueError):
                    args = str(tc.get("arguments"))
                parts.append(f"[called tool {tc.get('name')} with {_clip(args, 600)}]")
            out.append("[assistant]\n" + ("\n".join(parts) or "(empty)"))
            continue
        out.append(f"[{role or 'user'}]\n{_clip(content, per_message)}")
    return "\n\n".join(out)


def _split_chunks(text: str, max_chars: int) -> list[str]:
    """Split a transcript on paragraph boundaries, never mid-message by choice."""
    if max_chars <= 0 or len(text) <= max_chars:
        return [text]
    chunks: list[str] = []
    buf: list[str] = []
    size = 0
    for para in text.split("\n\n"):
        add = len(para) + 2
        if buf and size + add > max_chars:
            chunks.append("\n\n".join(buf))
            buf, size = [], 0
        buf.append(para)
        size += add
    if buf:
        chunks.append("\n\n".join(buf))
    return chunks


def _extractive(transcript: str, limit: int = 4000) -> str:
    """Deterministic fallback: keep the start (the goal) and the latest work."""
    note = "[Model summary unavailable — deterministic digest follows.]\n"
    body = _clip(transcript, max(200, limit - len(note)))
    return note + body


# Lines worth keeping from tool output when the model cannot summarize: errors
# carry the facts the next step needs, routine output does not.
_ERROR_RE = re.compile(
    r"\b(?:error|failed|failure|traceback|exception|undefined reference|"
    r"cannot|can't|not found|no such file|segmentation fault)\b", re.IGNORECASE)


def _digest(messages: list[dict], limit: int = 4000, previous: str = "") -> str:
    """Structured handoff for when the summarizer is unavailable.

    A blind clip of the raw transcript keeps shell noise and loses the goal. This
    extracts the durable facts instead: the goal, the actions (exact paths and
    commands), any earlier summary, and the errors seen. It is deterministic, so
    a failed summarizer still leaves the next turn with a usable thread.
    """
    goals: list[str] = []
    actions: list[str] = []
    carried: list[str] = []
    errors: list[str] = []

    for m in messages:
        role = m.get("role")
        content = str(m.get("content") or "")
        if role == "user":
            if content.startswith(COMPACTION_HEADER):
                carried.append(content)
                continue
            if content.startswith("[Harness]") or content.startswith("[Tool results"):
                continue
            text = " ".join(content.split())[:240]
            if text:
                goals.append(text)
        elif role == "assistant":
            text = " ".join(content.split())[:240]
            if text:
                actions.append(text)
            for tc in m.get("tool_calls") or []:
                args = tc.get("arguments") or {}
                hint = (args.get("path") or args.get("file") or args.get("command")
                        or args.get("pattern") or args.get("query") or "")
                hint = " ".join(str(hint).split())[:120]
                actions.append(f"called {tc.get('name')} {hint}".strip())
        elif role == "tool":
            name = m.get("tool_name") or "tool"
            for line in content.splitlines():
                if _ERROR_RE.search(line):
                    errors.append(f"{name}: {line.strip()[:180]}")

    parts: list[str] = []
    if goals:
        seen: list[str] = []
        for g in goals:
            if g not in seen:
                seen.append(g)
        parts.append("**Goal**\n" + "\n".join(f"- {g}" for g in seen[:6]))
    earlier = previous or "\n\n".join(carried)
    if earlier:
        # Keep the carried summary near the head: _clip preserves the head, and
        # dropping it on a failed re-summarization is how facts disappear.
        parts.append("**Earlier summary**\n" + _clip(earlier, max(600, limit // 2)))
    if actions:
        parts.append("**Work done (most recent last)**\n"
                     + "\n".join(f"- {a[:180]}" for a in actions[-20:]))
    if errors:
        parts.append("**Errors seen**\n" + "\n".join(f"- {e[:180]}" for e in errors[-10:]))
    note = "[Model summary unavailable — deterministic digest follows.]\n"
    return _clip(note + "\n\n".join(parts), max(200, limit))


def _summarize(transcript: str, summarize, *, chunk_chars: int,
               max_chunks: int, max_summary_chars: int,
               previous: str = "", digest: str = "") -> tuple[str, bool]:
    """Summarize, chunking very long transcripts. Returns (text, used_fallback).

    `previous` is the summary being replaced: it is handed to the model as
    material to fold in, so repeated compactions refine one handoff instead of
    re-compressing a summary from scratch (which loses a little each time).
    """
    chunks = _split_chunks(transcript, chunk_chars)
    if len(chunks) > max_chunks:
        # Keep the opening (the original goal) and the most recent parts.
        chunks = chunks[:1] + chunks[-(max_chunks - 1):]

    prev_block = ""
    if previous:
        prev_block = (
            "[Summary so far — keep every fact that is still true and update it "
            "with the new work below. Do not restate it verbatim or drop details.]\n"
            f"{previous}\n\n[New transcript to fold in]\n")

    if len(chunks) == 1:
        try:
            text = summarize(SUMMARY_SYSTEM, prev_block + chunks[0])
            if text and text.strip():
                return text.strip(), False
        except Exception:
            pass
        return (digest or _extractive(transcript, max_summary_chars)), True

    parts: list[str] = []
    fallback = False
    for i, chunk in enumerate(chunks, 1):
        try:
            part = summarize(SUMMARY_SYSTEM,
                             f"[Part {i} of {len(chunks)}]\n\n{chunk}")
            if part and part.strip():
                parts.append(part.strip())
                continue
        except Exception:
            pass
        fallback = True
        parts.append(_extractive(chunk, max_summary_chars // max(1, len(chunks))))

    merged = "\n\n".join(f"### Part {i}\n{p}" for i, p in enumerate(parts, 1))
    try:
        text = summarize(MERGE_SYSTEM, prev_block + merged)
        if text and text.strip():
            return text.strip(), fallback
    except Exception:
        fallback = True
    return (digest or _clip(merged, max_summary_chars)), fallback


# ---------------------------------------------------------------------------
# The operation
# ---------------------------------------------------------------------------
def compact(messages: list[dict], summarize, *, trigger_tokens: int | None = None,
            keep_tokens: int = 5000, keep_min: int = 4, per_message: int = 4000,
            chunk_chars: int = 24000, max_chunks: int = 6,
            max_summary_chars: int = 6000, min_chars: int = 1000,
            max_tail_tokens: int | None = None) -> dict | None:
    """Summarize the older part of `messages` in place.

    `trigger_tokens=None` forces a compaction (manual /compact or a stretch
    boundary); otherwise it only runs when the conversation is larger than the
    trigger. `max_tail_tokens` caps the verbatim tail so one huge tool result
    cannot leave the context at the trigger again. Returns a stats dict, or None
    when there is nothing to do.
    """
    before = estimate_tokens(messages)
    if trigger_tokens is not None and before <= trigger_tokens:
        return None
    if len(messages) <= keep_min:
        return None

    # A previous compaction note is carried forward, not re-summarized blindly:
    # it is dense already, and summary-of-summary is how facts get lost.
    start = 0
    previous = ""
    if messages and str(messages[0].get("content") or "").startswith(COMPACTION_HEADER):
        previous = str(messages[0]["content"])
        start = 1

    cut = safe_cut(messages, keep_tokens, keep_min, max_tail_tokens=max_tail_tokens)
    if cut <= start or cut >= len(messages):
        return None

    older, recent = messages[start:cut], messages[cut:]
    if not older:
        return None
    if max_tail_tokens and recent:
        # The newest messages can each be larger than the whole allowance (one
        # big read_file). Trim their *content* — head and tail, idempotently — so
        # compaction actually leaves room to work instead of landing just under
        # the trigger and immediately firing again.
        per_chars = max(800, (max_tail_tokens * 4) // max(1, len(recent)))
        for m in recent:
            content = m.get("content")
            if isinstance(content, str) and len(content) > per_chars:
                m["content"] = _clip(content, per_chars)
    transcript = render(older, per_message=per_message)
    # Summarizing a tiny tail costs an LLM call and can make the context bigger.
    if len(transcript) < min_chars:
        return None
    digest = _digest(older, max_summary_chars, previous=previous)
    summary, fallback = _summarize(
        transcript, summarize, chunk_chars=chunk_chars,
        max_chunks=max_chunks, max_summary_chars=max_summary_chars,
        previous=previous, digest=digest)
    summary = _clip(summary.strip(), max_summary_chars).strip()
    if not summary:
        summary, fallback = digest, True

    note = {
        "role": "user",
        "content": f"{COMPACTION_HEADER}\n\n{summary}\n\n{COMPACTION_FOOTER}",
    }
    messages[:] = [note, *recent]

    return {
        "before": before,
        "after": estimate_tokens(messages),
        "summarized": cut - start,
        "kept": len(recent),
        "summary_chars": len(summary),
        "fallback": fallback,
    }
