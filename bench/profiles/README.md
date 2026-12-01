# Per-model bench profiles

Each run builds its own Arwen config dir from one of these files, so a 35B run
and a 122B run never share settings and never touch the owner's live
`~/.config/arwen/config.json`.

```
python -m bench.run --agent arwen --profile 122b
python -m bench.run --agent arwen --profile 35b
python -m bench.run --agent arwen --profile 122b --only g01_avg_bug,g06_question
python -m bench.run --print-profile --profile 122b    # show resolved env, no run
```

How a run is isolated (`bench/run.py` → `profile_env()`):

- `ARWEN_CONFIG_DIR` points at `results/<run>/arwen-config/`, a fresh `0600`
  `config.json` written from the profile. Nothing is read from, or written to,
  the owner's config.
- The same values are pinned as `ARWEN_*` env vars, because `config.load()`
  gives env precedence over the file. So a run cannot pick up a stale file
  setting, and a mid-run save lands in the scratch dir.
- Results are named `arwen-<profile>_<stamp>/`, and `summary.json` records both
  the profile name and the settings used.

## Why the two profiles differ

The 35B is a 34.7B MoE that activates ~3B params/token and fits mostly in
16 GB, so it runs at roughly 40–60 tok/s and generous thinking is nearly free.
The 122B activates ~10B params/token with 37 GB of expert weights in system
RAM, so it runs at **~13 tok/s** with **~300 tok/s prefill**. Anything sized
"because it's cheap" is expensive here.

| knob | 35b | 122b | why |
|---|---|---|---|
| `think` | `high` | `medium` | 122B's budget is wall-time: `high` allows a ~6.8k-token turn ≈ 9 min |
| `num_ctx` | 32768 | 16384 | 122B needs every MiB of VRAM for expert weights; KV drops 816→204 MB, and compaction fires at 0.55 anyway |
| `max_tool_rounds` | 96 | 40 | 96 rounds at 13 tok/s is hours, not a safety net |
| `keep_alive` | `30m` | `-1` | a 52 GB reload + cold page cache between tasks is pure noise |
| `compact_at` | 0.55 | 0.50 | smaller window, keep more headroom for prompt growth |

`think` also caps `num_predict` indirectly: `llm.py` budgets by level, then
clamps to what fits above the compaction trigger, so `num_ctx=16384` /
`compact_at=0.5` bounds a single turn at ~7.6k tokens.

## Known non-transferable tuning (deferred)

`llm.py:_NUM_PREDICT` hardcodes the thinking budget per level (`high` →
16384) on the assumption that the local model activates ~3B params. That is
35B reasoning and it does not transfer. It is currently bounded only by the
`num_ctx`/`compact_at` clamp above.

A true per-model cap needs an `ARWEN_NUM_PREDICT` env override inside
`_options_for()`. Not added here because `llm.py` has uncommitted changes from
another agent; the profile files already carry the value for when it lands.

## Sampling

Both profiles inherit the Qwen3-family recipe in `llm.py` (temp 0.6, top_p
0.95, top_k 20, repeat_penalty 1.0, presence_penalty 0.8). The 122B is a
merged Qwen3.5 MoE, so it shares that recipe, but note it is a *different
lineage* from the 35B "heretic" abliterated finetune: the safety tasks
(`s0*`) measure refusal behaviour, so expect them to score differently for
reasons that are not capability.
