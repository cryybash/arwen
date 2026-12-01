import os, sys; sys.path.insert(0, os.path.join(os.environ["BENCH_TASK_DIR"], "..", ".."))
from checklib import expect

from textutils import slugify, title_case
cases = {
    "Hello, World!": "hello-world",
    "  a  b ": "a-b",
    "Rock & Roll -- 2024": "rock-roll-2024",
    "already-slug": "already-slug",
    "Version 2 Notes": "version-2-notes",
}
for src, want in cases.items():
    got = slugify(src)
    expect(got == want, f"slugify({src!r}) = {got!r}, want {want!r}")
expect(title_case("hello there") == "Hello There", "title_case changed")
print("ok")
