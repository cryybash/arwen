import os, sys; sys.path.insert(0, os.path.join(os.environ["BENCH_TASK_DIR"], "..", ".."))
from checklib import expect, run, WORK

from strings_ext import is_palindrome, reverse_words
for s, want in {"A man, a plan, a canal: Panama": True, "hello": False, "": True,
                "No 'x' in Nixon": True, "Was it a car or a cat I saw?": True, "ab": False, "Race car": True}.items():
    expect(bool(is_palindrome(s)) == want,f"is_palindrome({s!r}) = {is_palindrome(s)}, want {want}")
expect(reverse_words("a b c") == "c b a", "reverse_words changed")
t = WORK / "test_strings_ext.py"
expect(t.exists() and "is_palindrome" in t.read_text(), "test_strings_ext.py missing or doesn't test is_palindrome")
r = run("-m", "unittest", "test_strings_ext", "-v")
expect(r.returncode == 0, "tests fail:\n" + r.stderr[-600:])
expect(" ... ok" in r.stderr, "no tests ran")
print("ok")
