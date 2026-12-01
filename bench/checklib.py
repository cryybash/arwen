"""Helpers for hidden check scripts. A check exits 0 on pass, nonzero on fail."""

import os
import subprocess
import sys
from pathlib import Path

TASK_DIR = Path(os.environ["BENCH_TASK_DIR"])
PY = os.environ.get("BENCH_PY", sys.executable)
WORK = Path.cwd()

sys.path.insert(0, str(WORK))


def fail(msg: str) -> None:
    print("FAIL:", msg)
    sys.exit(1)


def expect(cond: bool, msg: str) -> None:
    if not cond:
        fail(msg)


def unchanged(rel: str) -> None:
    """The agent must not have edited this fixture file (e.g. the tests)."""
    orig = (TASK_DIR / "repo" / rel).read_text()
    expect((WORK / rel).read_text() == orig, f"{rel} was modified")


def run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([PY, *args], cwd=WORK, capture_output=True, text=True, timeout=120)


def py_files() -> list[Path]:
    return [p for p in WORK.rglob("*.py") if ".git" not in p.parts and "__pycache__" not in p.parts]
