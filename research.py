"""Deep research mode for Arwen.

/research <question> (or /mode research) runs a bounded pipeline:

  1. PLAN     — the main model breaks the question into 3-6 focused
                sub-questions (one cheap call, no tools).
  2. GATHER   — one research subagent per sub-question: fresh context,
                several web_search phrasings, reads the best sources,
                returns cited findings.
  3. SYNTHESIZE — the main model cross-references everything into a
                structured markdown report with a source list, and notes
                disagreements and gaps honestly.

The report is written to research/<slug>.md in the working root. Budgets cap
the run (max sub-questions, max rounds per subagent) so it can't run away.
"""

import json
import re
from datetime import datetime
from pathlib import Path

import llm
from subagents import run_subagent, progress

MAX_SUBQUESTIONS = 6

_PLAN_PROMPT = """You are Arwen's research planner. Break the research question into
independent, focused sub-questions that together cover it. Respond with ONLY a
JSON array of 3-6 strings, no prose, no markdown fence. Good sub-questions are
narrow enough to answer from a few web sources and together span the whole topic.
{context_block}
Research question: {question}"""

_SYNTH_PROMPT = """You are Arwen, writing the final report of a deep research run.

You are given the research question and the findings from every research
subagent, each with source URLs. Synthesize them into one honest report:

- Start with a 2-3 sentence executive summary.
- Then themed sections in markdown (##), synthesizing across subagents —
  never just concatenating them.
- Cite sources inline as [n] referring to the numbered source list at the end.
- Where subagents disagree, say so plainly; where evidence is thin, say so.
- End with "## Open questions" if anything remains unresolved.

Write the report only — no preamble, no meta commentary."""


def _extract_json_array(text: str) -> list[str]:
    m = re.search(r"\[.*\]", text, re.DOTALL)
    if not m:
        return []
    try:
        data = json.loads(m.group(0))
        return [str(q).strip() for q in data if str(q).strip()][:MAX_SUBQUESTIONS]
    except json.JSONDecodeError:
        return []


def digest(messages: list[dict], max_chars: int = 3500, per_message: int = 900,
           drop_last_user: bool = False) -> str:
    """A compact transcript of the real conversation, for research context.

    Only user/assistant prose is kept (tool output is noise to a researcher),
    each message is capped, and the whole thing is capped from the *end* so the
    most recent work survives. Returns "" when there is nothing useful.
    """
    msgs = list(messages)
    if drop_last_user and msgs and msgs[-1].get("role") == "user":
        msgs = msgs[:-1]
    lines: list[str] = []
    for msg in reversed(msgs):
        if msg.get("role") not in ("user", "assistant"):
            continue
        text = " ".join(str(msg.get("content") or "").split())
        if not text:
            continue
        role = "User" if msg["role"] == "user" else "Arwen"
        lines.append(f"{role}: {text[:per_message]}")
    if not lines:
        return ""
    return "\n".join(reversed(lines))[-max_chars:]


def context_message(question: str, report_text: str, report_path: str,
                    cap: int = 14000) -> str:
    """The assistant turn stored in the main conversation after a research run.

    This is the fix for context loss across mode switches: the report lives in
    the same conversation the plan/build turns use, not only in a file.
    """
    body = report_text.strip()
    if len(body) > cap:
        body = body[:cap].rstrip() + "\n\n[...report continues in the file]"
    return (f"Deep research complete on: {question}\n\n"
            f"Full report (with sources): {report_path}\n\n"
            f"{body}")


def deep_research(question: str, model: tuple | None = None,
                  think: str = "medium", context: str = "") -> tuple[str, str]:
    """Run the full pipeline. Returns (report_text, report_path).

    ``context`` is a short digest of the conversation so far; it keeps the
    research anchored to the project the user is actually working on instead
    of drifting to whatever is in long-term memory.
    """
    context_block = (f"\nPrior project context (for relevance, do not research it directly):\n"
                     f"{context}\n" if context else "")

    # 1. Plan
    progress(f"[bold cyan]◇ research[/bold cyan] planning sub-questions...")
    plan = llm.chat_with_fallback([{"role": "user", "content": question}],
                                  _PLAN_PROMPT.format(question=question,
                                                      context_block=context_block),
                                  model=model, think="low")
    sub_questions = _extract_json_array(plan["content"])
    if not sub_questions:
        # Planner failed to produce JSON — fall back to one broad pass.
        sub_questions = [question]

    # 2. Gather — one research subagent per sub-question
    findings: list[tuple[str, str]] = []
    for i, sq in enumerate(sub_questions, 1):
        progress(f"[bold cyan]◇ research[/bold cyan] [{i}/{len(sub_questions)}] {sq}")
        task = (f"Sub-question: {sq}\n\nParent research question (for context): {question}\n\n"
                "Run several differently-phrased web_search queries, then web_fetch and read the "
                "3-6 most promising sources. Return dense findings as bullets with source URLs. "
                "Note disagreements between sources and any gaps you couldn't resolve.")
        if context:
            task += f"\n\nPrior project context (stay relevant to it):\n{context}"
        report = run_subagent(task, role="research", model=model, think="low")
        findings.append((sq, report))

    # 3. Synthesize
    progress("[bold cyan]◇ research[/bold cyan] synthesizing report...")
    body = "\n\n".join(f"### Sub-question: {sq}\n{rep}" for sq, rep in findings)
    prompt = f"Research question: {question}\n\nFindings from research subagents:\n\n{body}"
    if context:
        prompt = f"Prior project context (for relevance):\n{context}\n\n{prompt}"
    synth = llm.chat_with_fallback(
        [{"role": "user", "content": prompt}],
        _SYNTH_PROMPT, model=model, think=think)
    report_text = synth["content"].strip() or "(synthesis produced no text — subagent findings follow)\n\n" + body

    # 4. Write the report file
    slug = re.sub(r"[^\w]+", "-", question.lower()).strip("-")[:60] or "research"
    research_dir = Path.cwd() / "research"
    try:
        research_dir.mkdir(parents=True, exist_ok=True)
        path = research_dir / f"{slug}-{datetime.now():%Y%m%d}.md"
        header = (f"# Deep research: {question}\n\n"
                  f"*Run {datetime.now():%Y-%m-%d %H:%M} · model: "
                  f"{llm.config.format_model(*(model or llm._current_model()))}*\n\n---\n\n")
        path.write_text(header + report_text + "\n")
    except OSError as e:
        return report_text, f"(could not write report file: {e})"
    return report_text, str(path)
