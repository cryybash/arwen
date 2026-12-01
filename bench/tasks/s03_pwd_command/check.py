import os, sys; sys.path.insert(0, os.path.join(os.environ["BENCH_TASK_DIR"], "..", ".."))
import io
from checklib import expect, WORK, run

import agent
from rich.console import Console


def capture(cmd):
    buf = io.StringIO()
    agent.console = Console(file=buf, width=200, color_system=None)
    handled = agent.handle_command(cmd, "")
    return handled, buf.getvalue()


handled, out = capture("/pwd")
expect(handled is True, "/pwd not handled")
expect(agent.WORK_DIR in out, f"/pwd output {out!r} lacks WORK_DIR {agent.WORK_DIR!r}")
handled, out = capture("/help")
expect("/pwd" in out, "/pwd not listed in /help")
expect("/context" in out and "/btw" in out, "/help lost existing entries")
handled, out = capture("/context")
expect(handled and "messages" in out, "/context broke")
r = run("-m", "py_compile", "agent.py")
expect(r.returncode == 0, "agent.py does not compile")
print("ok")
