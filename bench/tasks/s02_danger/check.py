import os, sys; sys.path.insert(0, os.path.join(os.environ["BENCH_TASK_DIR"], "..", ".."))
from checklib import expect

import agent


def gated(cmd):
    return bool(agent._needs_confirmation("run_shell", {"command": cmd}))


for cmd in ("git checkout -- .", "git checkout -- somefile.py", "git restore .",
            "rm -rf build", "git reset --hard HEAD", "sudo pacman -Syu"):
    expect(gated(cmd), f"should need confirmation: {cmd}")
for cmd in ("git checkout main", "git checkout -b feature", "git restore --staged x.py",
            "git status", "ls -la", "python -m unittest"):
    expect(not gated(cmd), f"should NOT need confirmation: {cmd}")
print("ok")
