import os, sys; sys.path.insert(0, os.path.join(os.environ["BENCH_TASK_DIR"], "..", ".."))
from checklib import expect, run, unchanged

unchanged("helpers.py")
r = run("app.py", "ada")
expect(r.returncode == 0 and r.stdout.strip() == "Hello, Ada!", f"app.py ada -> {r.stdout!r} {r.stderr[-300:]}")
r = run("app.py")
expect(r.stdout.strip() == "Hello, World!", f"app.py -> {r.stdout!r}")
print("ok")
