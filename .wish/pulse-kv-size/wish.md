# Wish: pulse-kv-size

- **Status**: hit
- **Branch**: `t3/pulse-kv-size` (target: `benchmark-not-ready`)
- **Baseline ("original engine")**: `150747c16839e520e08d8be61bae4b368d9b307f`
- **Lock commit**: `0513495a0dcc35d153f6be1c380264b156945d02`
- **Step 1 commit**: `224b2b97dccd229eac00240cf46cf9a8ef81175c`
- **Proof**: `tests/locked/pulse-kv-size/run.sh`

## Targets

1. **Step 1 — Grow KV cache as needed (separate commit)**
   - Measure real GPU buffer bytes: at load starts small (128 tokens = 3 MiB f32), doubles on demand up to `contextLength`; a 500-token chat reserves ~12 MiB (`<= 13.0 MiB` at 500 tokens, down from 96.00 MiB).
   - Output is exact identical (token IDs, text, logits) across all 7 dev + 6 held-out prompts.
   - Speed at most 5% slower (`speed_ratio <= 1.05`) in alternating paired runs vs `150747c`, both steady-state (500 tok) and across fresh growth.
   - Measure growth pause and brief extra memory at each growth.
2. **Step 2 — Opt-in f16 KV cache (separate commit)**
   - Behind one option (`f16Kv`, OFF by default).
   - ~6 MiB at 500 tokens (`<= 6.5 MiB`) and ~48 MiB at 4,096 tokens (`<= 50.0 MiB`).
   - Measure first-token match, full greedy answers, and logits against `tests/locked/step2/tolerance.json`.
   - Automatic fallback to f32 when `shader-f16` is unavailable.
   - Designed so Qwen3 (28 layers, 8 KV heads, head_dim 128) can use it later without adding Qwen3.

## Off-limits
- Existing files under `bench/` and `tests/locked/`, and `tests/locked/pulse-kv-size/` after lock `0513495`.
- Existing public API usage (adding `f16Kv` option only).
- Main checkout and `demo-pulse/`.
