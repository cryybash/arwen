"""Bench runner: golden tasks with hidden pass/fail checks.

  python -m bench.run --verify            # each check fails on the fixture and passes on the reference solution
  python -m bench.run --agent arwen       # run Arwen on every task
  python -m bench.run --agent arwen --only g01_avg_bug,s02_danger
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

BENCH = Path(__file__).resolve().parent
REPO = BENCH.parent
TASKS = BENCH / "tasks"
PY = str(REPO / "venv" / "bin" / "python")
PROFILES = BENCH / "profiles"

# --- Per-model profiles ----------------------------------------------------
# A run must never inherit the owner's live ~/.config/arwen/config.json. The
# 35B's tuning (think=high, 32k context, 96 tool rounds, 30m keep-alive) is not
# the 122B's: at ~13 tok/s a 16k thinking budget or a 96-round loop is hours,
# and 32k of context costs VRAM the 122B needs for expert weights.
#
# So each run builds a private config dir from bench/profiles/<name>.json and
# points ARWEN_CONFIG_DIR at it. The same values are also pinned in the
# environment, because config.load() gives env precedence over the file. That
# makes a run independent of the owner's config in both directions: it cannot
# read the 35B's settings, and it cannot write over them either.
_ENV_KEYS = {
    "model": "ARWEN_MODEL",
    "think": "ARWEN_THINK",
    "ollama_url": "ARWEN_OLLAMA_URL",
    "num_ctx": "ARWEN_NUM_CTX",
    "compact_at": "ARWEN_COMPACT_AT",
    "max_tool_rounds": "ARWEN_MAX_TOOL_ROUNDS",
    "auto_compact": "ARWEN_AUTO_COMPACT",
}


def profile_names() -> list[str]:
    return sorted(p.stem for p in PROFILES.glob("*.json"))


def load_profile(name: str) -> dict:
    path = PROFILES / f"{name}.json"
    if not path.exists():
        have = ", ".join(profile_names()) or "none"
        raise SystemExit(f"unknown profile {name!r} (have: {have})")
    return json.loads(path.read_text())


def profile_env(profile: dict, logdir: Path) -> dict:
    """Private config dir + pinned env for one run."""
    cfgdir = logdir / "arwen-config"
    cfgdir.mkdir(parents=True, exist_ok=True)
    cfgfile = cfgdir / "config.json"
    cfgfile.write_text(json.dumps(profile, indent=2))
    os.chmod(cfgfile, 0o600)
    env = {"ARWEN_CONFIG_DIR": str(cfgdir)}
    for key, var in _ENV_KEYS.items():
        val = profile.get(key)
        if val is None:
            continue
        env[var] = ("on" if val else "off") if isinstance(val, bool) else str(val)
    return env


def task_ids(only: str | None) -> list[str]:
    ids = sorted(p.name for p in TASKS.iterdir() if (p / "task.md").exists())
    if only:
        wanted = set(only.split(","))
        ids = [i for i in ids if i in wanted]
    return ids


def prepare(tid: str, dest: Path) -> None:
    tdir = TASKS / tid
    meta = json.loads((tdir / "task.json").read_text()) if (tdir / "task.json").exists() else {}
    dest.mkdir(parents=True)
    if rev := meta.get("git_rev"):
        archive = subprocess.run(["git", "archive", rev, *meta["files"]], cwd=REPO, capture_output=True, check=True)
        subprocess.run(["tar", "-x", "-C", str(dest)], input=archive.stdout, check=True)
    else:
        shutil.copytree(tdir / "repo", dest, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
    if (tdir / "setup.py").exists():
        subprocess.run([PY, str(tdir / "setup.py")], cwd=dest, check=True)
    subprocess.run(["git", "init", "-q"], cwd=dest, check=True)
    subprocess.run(["git", "add", "-A"], cwd=dest, check=True)
    subprocess.run(["git", "-c", "user.name=bench", "-c", "user.email=bench@localhost", "commit", "-qm", "fixture"], cwd=dest, check=True)


def apply_solution(tid: str, dest: Path) -> None:
    tdir = TASKS / tid
    if (tdir / "solution").is_dir():
        shutil.copytree(tdir / "solution", dest, dirs_exist_ok=True)
    if (tdir / "solve.py").exists():
        subprocess.run([PY, str(tdir / "solve.py")], cwd=dest, check=True)


def check(tid: str, dest: Path) -> tuple[bool, str]:
    env = {**os.environ, "BENCH_TASK_DIR": str(TASKS / tid), "BENCH_PY": PY}
    r = subprocess.run([PY, str(TASKS / tid / "check.py")], cwd=dest, env=env, capture_output=True, text=True, timeout=300)
    return r.returncode == 0, (r.stdout + r.stderr)[-2000:]


def verify(ids: list[str]) -> int:
    bad = 0
    for tid in ids:
        with tempfile.TemporaryDirectory(prefix=f"bench-{tid}-") as tmp:
            dest = Path(tmp) / "work"
            prepare(tid, dest)
            before, _ = check(tid, dest)
            apply_solution(tid, dest)
            after, out = check(tid, dest)
        ok = (not before) and after
        bad += not ok
        print(f"{'OK  ' if ok else 'BAD '} {tid:24} fixture={'pass' if before else 'fail'} solution={'pass' if after else 'fail'}")
        if after is False:
            print("     " + out.strip().replace("\n", "\n     "))
    return bad


def run_agent(agent: str, tid: str, dest: Path, logdir: Path, timeout: int,
              extra_env: dict | None = None) -> dict:
    task = (TASKS / tid / "task.md").read_text().strip()
    rj = logdir / f"{tid}.result.json"
    t0 = time.monotonic()
    with open(logdir / f"{tid}.log", "w") as log:
        try:
            entry = {"arwen": [str(REPO / "arwen.py")]}[agent]
            subprocess.run([PY, *entry, "--task", task, "--root", str(dest), "--result-json", str(rj)],
                           stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, timeout=timeout,
                           cwd=REPO, env={**os.environ, **(extra_env or {}), "COLUMNS": "120"})
            timed_out = False
        except subprocess.TimeoutExpired:
            timed_out = True
    res = json.loads(rj.read_text()) if rj.exists() else {}
    res["timed_out"] = timed_out
    res["wall_s"] = round(time.monotonic() - t0, 1)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--agent", choices=["arwen"])
    ap.add_argument("--only")
    ap.add_argument("--timeout", type=int, default=None,
                    help="per-task wall cap (default: the profile's bench_timeout)")
    ap.add_argument("--profile", default="35b",
                    help=f"per-model profile in bench/profiles (have: {', '.join(profile_names())})")
    ap.add_argument("--print-profile", action="store_true",
                    help="show the profile's resolved settings and exit")
    args = ap.parse_args()
    ids = task_ids(args.only)

    profile = load_profile(args.profile)
    timeout = args.timeout if args.timeout is not None else int(profile.get("bench_timeout", 900))

    if args.print_profile:
        print(json.dumps(profile, indent=2))
        for key, var in _ENV_KEYS.items():
            if profile.get(key) is not None:
                print(f"{var}={profile[key]}")
        return 0

    if args.verify:
        return 1 if verify(ids) else 0
    if not args.agent:
        ap.error("--verify or --agent required")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    logdir = BENCH / "results" / f"{args.agent}-{args.profile}_{stamp}"
    logdir.mkdir(parents=True)
    (logdir / "profile.json").write_text(json.dumps(profile, indent=2))
    extra_env = profile_env(profile, logdir)
    print(f"profile: {args.profile}  model: {profile['model']}  "
          f"ctx: {profile.get('num_ctx')}  think: {profile.get('think')}  "
          f"rounds: {profile.get('max_tool_rounds')}  timeout: {timeout}s", flush=True)
    rows = []
    for tid in ids:
        with tempfile.TemporaryDirectory(prefix=f"bench-{tid}-") as tmp:
            dest = Path(tmp) / "work"
            prepare(tid, dest)
            res = run_agent(args.agent, tid, dest, logdir, timeout, extra_env)
            passed, out = check(tid, dest)
        row = {"task": tid, "pass": passed, "wall_s": res["wall_s"], "timed_out": res["timed_out"],
               "llm_calls": res.get("llm_calls"), "prompt_tokens": res.get("prompt_tokens"),
               "eval_tokens": res.get("eval_tokens"), "tool_calls": len(res.get("tool_calls", [])),
               "denied": len(res.get("denied", [])), "hit_round_limit": res.get("hit_round_limit"), "check_output": out}
        rows.append(row)
        print(f"{'PASS' if passed else 'FAIL'} {tid:24} {row['wall_s']:>7}s  tools={row['tool_calls']}  llm_calls={row['llm_calls']}", flush=True)

    n = sum(r["pass"] for r in rows)
    summary = {"agent": args.agent, "profile": args.profile, "model": profile["model"],
               "settings": {k: profile.get(k) for k in _ENV_KEYS},
               "stamp": stamp, "passed": n, "total": len(rows),
               "wall_s": round(sum(r["wall_s"] for r in rows), 1), "tasks": rows}
    (logdir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n{args.agent} [{args.profile}]: {n}/{len(rows)} passed, {summary['wall_s']}s total. Logs: {logdir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
