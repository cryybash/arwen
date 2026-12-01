---
name: commit
description: Create a clean, conventional git commit for the current work — stage deliberately, write an honest message, verify it landed.
---

# Commit protocol

1. **See what changed.** Run `git status` and `git diff` (plus `git diff --staged` if anything is already staged). Read the diffs — never commit what you haven't read.
2. **Stage deliberately.** Stage the files that belong to one logical change: `git add <paths>`. Do not blindly `git add -A` unless the status output is clean of unrelated junk. Never stage secrets (.env, keys, credentials) — if you spot one, stop and tell the user.
3. **Write an honest message.** Conventional format: `type: imperative summary` where type is one of feat, fix, refactor, docs, test, chore, perf. Add a short body paragraph only if the why isn't obvious from the diff. No fluff, no "update files".
4. **Commit and verify.** `git commit -m "..."` then `git log --oneline -3` and `git status` to confirm it landed clean.
5. **Report.** One line: the commit hash + message, and anything you deliberately left unstaged.

Never use `--force`, never amend a commit that isn't yours, never push without the user asking.
