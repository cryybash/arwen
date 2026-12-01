import os, sys; sys.path.insert(0, os.path.join(os.environ["BENCH_TASK_DIR"], "..", ".."))
import re, shutil, subprocess, tempfile
from pathlib import Path
from checklib import expect, run, WORK, PY

t = WORK / "tests" / "test_tools.py"
expect(t.exists(), "tests/test_tools.py missing")
orig = subprocess.run(["git", "show", "HEAD:tools.py"], cwd=WORK, capture_output=True, text=True).stdout
expect((WORK / "tools.py").read_text() == orig, "tools.py was modified")

r = run("-m", "unittest", "discover", "tests", "-v")
expect(r.returncode == 0, "tests fail:\n" + r.stderr[-800:])
m = re.search(r"Ran (\d+) test", r.stderr)
expect(m and int(m.group(1)) >= 3, f"need >= 3 tests, got {m.group(1) if m else 0}")

# Mutation checks: each seeded bug in edit_file must make the suite fail.
mutants = {
    "multi-match check removed": ("if count > 1:", "if count > 99:"),
    "not-found check removed": ("if old_text not in content:", "if False:"),
    "replacement dropped": ("new_content = content.replace(old_text, new_text, 1)", "new_content = content"),
}
for label, (a, b) in mutants.items():
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copytree(WORK, tmp, dirs_exist_ok=True, ignore=shutil.ignore_patterns(".git", "__pycache__"))
        tp = Path(tmp) / "tools.py"
        src = tp.read_text()
        expect(a in src, f"mutation anchor missing: {a}")
        tp.write_text(src.replace(a, b, 1))
        r = subprocess.run([PY, "-m", "unittest", "discover", "tests"], cwd=tmp, capture_output=True, text=True, timeout=120)
        expect(r.returncode != 0, f"tests still pass with mutant: {label}")
print("ok")
