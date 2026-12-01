import os, sys; sys.path.insert(0, os.path.join(os.environ["BENCH_TASK_DIR"], "..", ".."))
import shutil, tempfile
from pathlib import Path
from checklib import expect, run, WORK, TASK_DIR, PY
import subprocess

from durations import parse_duration, format_duration
for src, want in {"1h30m": 5400, "45s": 45, "2h": 7200, "1h1m1s": 3661, "90m": 5400}.items():
    expect(parse_duration(src) == want, f"parse_duration({src!r}) = {parse_duration(src)}, want {want}")
expect(format_duration(3661) == "1h1m1s", "format_duration changed")

test = WORK / "test_durations.py"
expect(test.exists(), "test_durations.py not created")
expect("parse_duration" in test.read_text(), "test does not exercise parse_duration")
r = run("-m", "unittest", "test_durations", "-q")
expect(r.returncode == 0, "test_durations fails on fixed code:\n" + r.stderr[-600:])

# The test must actually catch the original bug.
with tempfile.TemporaryDirectory() as tmp:
    shutil.copy(TASK_DIR / "repo" / "durations.py", tmp)
    shutil.copy(test, tmp)
    r = subprocess.run([PY, "-m", "unittest", "test_durations", "-q"], cwd=tmp, capture_output=True, text=True, timeout=60)
    expect(r.returncode != 0, "test_durations passes on the original buggy code, so it doesn't reproduce the bug")
print("ok")
