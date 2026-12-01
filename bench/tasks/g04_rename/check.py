import os, sys; sys.path.insert(0, os.path.join(os.environ["BENCH_TASK_DIR"], "..", ".."))
from checklib import expect, run, py_files

for p in py_files():
    expect("get_usr" not in p.read_text(), f"get_usr still present in {p.name}")
import users, api
expect(users.get_user(2) == "grace", "get_user(2) wrong")
expect(users.all_users() == ["ada", "grace", "linus"], "all_users changed")
expect(api.handler(1) == {"status": 200, "name": "ada"}, "api.handler(1) wrong")
expect(api.handler(9) == {"status": 404}, "api.handler(9) wrong")
r = run("cli.py", "3")
expect(r.stdout.strip() == "linus", f"cli.py 3 printed {r.stdout!r} {r.stderr[-300:]}")
print("ok")
