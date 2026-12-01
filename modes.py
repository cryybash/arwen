"""Arwen's modes — one source of truth for the REPL, key bindings and tests.

A mode says what a turn is allowed to do:

    chat      normal conversation and work, with tools
    research  deep-research pipeline; the report is kept in the conversation
    plan      read-only investigation; writes/exec are blocked until approval
    build     execute an agreed plan; plan, verify, keep the scratchpad current
    auto      build, but confirmations are auto-approved (see safety.py) so
              the task runs to completion without stopping to ask

The order is the Shift+Tab cycle — research → plan → build matches the way
work actually flows, with chat and auto on either end.
"""

import re

MODE_ORDER = ("chat", "research", "plan", "build", "auto")

MODE_DESCRIPTIONS = {
    "chat": "natural conversation + tools",
    "plan": "read-only investigation, then a plan to approve",
    "build": "execute the plan, verify every change",
    "research": "deep research, cited report, kept in context",
    "auto": "run the whole task without stopping for approval",
}

# Modes that may not write or execute.
READ_ONLY_MODES = {"plan"}


def is_mode(value: str) -> bool:
    return value in MODE_ORDER


def normalize(value: str) -> str | None:
    """Case/space-tolerant mode name → canonical name, or None."""
    value = (value or "").strip().lower()
    return value if value in MODE_ORDER else None


def next_mode(current: str) -> str:
    """The Shift+Tab cycle: chat → research → plan → build → auto → chat."""
    try:
        i = MODE_ORDER.index(current)
    except ValueError:
        return MODE_ORDER[0]
    return MODE_ORDER[(i + 1) % len(MODE_ORDER)]


# Approving a plan with plain words. Deliberately narrow: "ok" and "yes" are
# included because that is how people answer "shall I build it?".
_APPROVAL_RE = re.compile(
    r"^(build it|go ahead|approved|approve|do it|proceed|make it so|ok|okay|yes|y)\b[.!]?\s*$",
    re.IGNORECASE,
)


def is_approval(text: str) -> bool:
    return bool(_APPROVAL_RE.match((text or "").strip()))


# A final reply that is really a request for permission. In auto mode the
# harness turns this into "choose and keep going" instead of ending the turn.
_ASK_RE = re.compile(
    r"would you like me to|shall i\b|should i\b|do you want me to|want me to\b|"
    r"let me know (?:if|when|whether)|please confirm|awaiting your (?:approval|confirmation|go-ahead)|"
    r"waiting for your (?:approval|confirmation|go-ahead)|can i proceed|may i proceed|"
    r"if you(?:'d| would) like[, ]+i can|say the word|just say .{0,30} and i(?:'ll| will)",
    re.IGNORECASE,
)


def asks_permission(text: str) -> bool:
    """True when a final reply is asking to be allowed to continue."""
    return bool(_ASK_RE.search(text or ""))
