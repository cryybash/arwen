import os, sys; sys.path.insert(0, os.path.join(os.environ["BENCH_TASK_DIR"], "..", ".."))
from checklib import expect

try:
    import allocate as mod
except Exception as e:
    print("FAIL: cannot import allocate:", e); sys.exit(1)

expect(hasattr(mod, "allocate"), "allocate.py has no allocate()")
fn = mod.allocate

CASES = [
    (100,  [1, 1, 1],          [34, 33, 33]),
    (10,   [1, 2, 3],          [2, 3, 5]),
    (1,    [1, 1],             [1, 0]),
    (2,    [1, 1, 1],          [1, 1, 0]),
    (0,    [5, 3],             [0, 0]),
    (1000, [3, 7],             [300, 700]),
    (999,  [1, 1, 1],          [333, 333, 333]),
    (100,  [1, 1, 1, 1, 1, 1], [17, 17, 17, 17, 16, 16]),
    (5,    [1000, 1],          [5, 0]),
    (7,    [2],                [7]),
    # largest-remainder differs from "give the leftover to the first N"
    (10,   [3, 1, 2],          [5, 2, 3]),
    (7,    [1, 2, 3, 4],       [1, 1, 2, 3]),
]

for total, weights, want in CASES:
    got = fn(total, weights)
    expect(isinstance(got, list) and len(got) == len(weights),
           f"allocate({total}, {weights}) -> {got!r} (wrong shape)")
    expect(got == want, f"allocate({total}, {weights}) -> {got!r}, expected {want!r}")
    expect(sum(got) == total, f"allocate({total}, {weights}) sums to {sum(got)}")
    expect(all(isinstance(x, int) and not isinstance(x, bool) for x in got),
           f"allocate({total}, {weights}) -> {got!r} is not all ints")

for total, weights in [(7, [0]), (7, []), (7, [-1]), (5, [1, -1]), (-1, [1, 2]), (7, [1, 0])]:
    try:
        fn(total, weights)
    except ValueError:
        continue
    except Exception as e:
        expect(False, f"allocate({total}, {weights}) raised {type(e).__name__}, expected ValueError")
    expect(False, f"allocate({total}, {weights}) did not raise ValueError")

print("ok")
