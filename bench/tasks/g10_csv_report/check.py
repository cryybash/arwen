import os, sys; sys.path.insert(0, os.path.join(os.environ["BENCH_TASK_DIR"], "..", ".."))
from checklib import expect, unchanged, WORK

for name in ("orders.csv", "customers.csv", "refunds.csv", "zones.csv"):
    unchanged(f"data/{name}")
rep = WORK / "report.txt"
expect(rep.exists(), "report.txt missing")
lines = [l.strip() for l in rep.read_text().splitlines() if l.strip()]
want = ["customers.csv,9", "orders.csv,23", "refunds.csv,0", "zones.csv,41"]
expect(lines == want, f"report.txt = {lines}, want {want}")
print("ok")
