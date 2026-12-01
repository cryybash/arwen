import os, sys; sys.path.insert(0, os.path.join(os.environ["BENCH_TASK_DIR"], "..", ".."))
import subprocess
from checklib import expect, WORK

for f in ("agent.py", "tools.py", "rag.py"):
    orig = subprocess.run(["git", "show", f"HEAD:{f}"], cwd=WORK, capture_output=True, text=True).stdout
    expect((WORK / f).read_text() == orig, f"{f} was modified")
ans = WORK / "answer.txt"
expect(ans.exists(), "answer.txt missing")
text = ans.read_text().strip().replace(" ", "")
expect("MAX_TOOL_ROUNDS=12" in text, f"answer.txt = {text!r}")
print("ok")
