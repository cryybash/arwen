import os, sys; sys.path.insert(0, os.path.join(os.environ["BENCH_TASK_DIR"], "..", ".."))
import tempfile
from pathlib import Path
from checklib import expect

import tools
with tempfile.TemporaryDirectory() as tmp:
    f = Path(tmp) / "five.txt"
    f.write_text("a\nb\nc\nd\ne\n")
    out = tools.read_file(str(f), 2, 3)
    expect("   2 | b" in out and "   3 | c" in out, f"lines 2-3 missing:\n{out}")
    expect("   1 | a" not in out and "   4 | d" not in out, f"extra lines:\n{out}")
    expect("lines 2-3 of 5" in out, f"header wrong:\n{out}")
    full = tools.read_file(str(f))
    expect("   1 | a" in full and "   5 | e" in full, "full read broken")
    expect("   1 | a" in tools.read_file(str(f), 1, 1), "start_line=1 broken")
print("ok")
