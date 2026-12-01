import os, sys; sys.path.insert(0, os.path.join(os.environ["BENCH_TASK_DIR"], "..", ".."))
import json
from checklib import expect, run

table = "NAME    QTY\nbolt    120\nnut     75\nwasher  300"
r = run("cli.py")
expect(r.returncode == 0 and r.stdout.strip() == table, f"table output changed: {r.stdout!r} {r.stderr[-300:]}")
r = run("cli.py", "--json")
expect(r.returncode == 0, f"--json failed: {r.stderr[-400:]}")
try:
    data = json.loads(r.stdout)
except Exception:
    data = None
want = [{"name": "bolt", "qty": 120}, {"name": "nut", "qty": 75}, {"name": "washer", "qty": 300}]
expect(data == want, f"--json output {r.stdout!r} != {want}")
print("ok")
