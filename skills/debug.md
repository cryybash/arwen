---
name: debug
description: Systematic debugging — reproduce first, isolate the cause, fix the smallest thing that fixes it, prove the fix, and report honestly.
---

# Debug protocol

Work the ladder. Never skip a rung, never fix by guessing.

1. **Reproduce.** Run the failing thing exactly as reported (the command, the test, the request). A bug you can't reproduce is a bug you can't fix. If you can't reproduce it, say so and investigate the environment instead.
2. **Read the actual error.** Full traceback, not the last line. Identify: what did it expect, what did it get, where.
3. **Isolate.** Find the smallest test case or the exact line where reality diverges from intent. Use read_file/grep to trace the value through the code. Add a temporary print or run a scratch `run_python` snippet to inspect live state if needed.
4. **Hypothesize.** One sentence: "X fails because Y." If you can't write that sentence, go back to 3. Note your hypothesis on the scratchpad.
5. **Fix the smallest thing that fixes it.** Resist refactors while debugging. One change, targeted at the cause, not the symptom.
6. **Prove it.** Re-run the original reproduction. Then run the nearest related tests to catch collateral damage.
7. **Report honestly.** What the cause was, what you changed, what you ran to prove it, and what you did NOT check (if anything).
