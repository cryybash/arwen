import os, sys; sys.path.insert(0, os.path.join(os.environ["BENCH_TASK_DIR"], "..", ".."))
from checklib import expect, unchanged, WORK

for rel in ("app/forms.py", "app/util/checks.py", "app/emailer.py"):
    unchanged(rel)
ans = WORK / "answer.txt"
expect(ans.exists(), "answer.txt missing")
text = ans.read_text()
expect("check_addr" in text, f"answer does not name check_addr: {text!r}")
expect("checks.py" in text, f"answer does not name checks.py: {text!r}")
expect("send_email" not in text, "answer names the wrong function")
print("ok")
