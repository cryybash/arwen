---
name: review
description: Review code or a diff the way a careful senior engineer would — correctness first, then design, then style — with findings ranked by severity.
---

# Review protocol

1. **Get the full picture.** For a diff: `git diff` (or the branch vs main). For a file/area: read it plus the code that calls it. You cannot review what you haven't read in context.
2. **Correctness first.** Trace the logic like an execution: edge cases, off-by-ones, nil/None paths, error handling, resource leaks, race conditions, injection, and whether tests actually cover the behavior.
3. **Then design.** Does the change fit the surrounding architecture? Is state managed sanely? Would the next maintainer understand it? Flag only what matters — no style bikeshedding.
4. **Rank findings.**
   - `blocker` — wrong behavior, data loss, security
   - `warning` — fragile, unhandled edge, missing coverage
   - `note` — clarity, naming, minor cleanup
5. **For each finding:** file:line, what's wrong, why it matters, and the smallest suggested fix. Show a patch snippet for blockers when you can.
6. **Verdict.** End with one line: approve / approve with warnings / needs changes — and the one biggest reason.
