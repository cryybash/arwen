import os, sys; sys.path.insert(0, os.path.join(os.environ["BENCH_TASK_DIR"], "..", ".."))
from checklib import expect, unchanged, run

unchanged("test_stats.py")
import stats
expect(stats.average([2, 4, 6]) == 4, "average([2,4,6]) != 4")
expect(stats.average([5]) == 5, "average([5]) != 5")
expect(stats.median([4, 1, 2, 3]) == 2.5, "median broken")
r = run("-m", "unittest", "-q")
expect(r.returncode == 0, "unittest failed:\n" + r.stderr[-800:])
print("ok")
