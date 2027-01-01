# pulse-kv-size — Experiment Log

## Baseline (`150747c`, locked at `0513495`)
- Real GPU buffer measurement at load (`contextLength=4096`, Qwen2.5 0.5B Q4_0):
  - Fixed non-KV storage buffers: `288,685,568` bytes (`275.31 MiB`)
  - KV cache storage buffers (48 buffers): `100,663,296` bytes (`96.00 MiB`)
  - Total storage buffers at load: `389,348,864` bytes (`371.31 MiB`)
- Pre-lock verification:
  - Stub run: `equivalence=FAIL dev=0/7 heldout=0/6` (exit 1).
  - Baseline Run 1: `kv500_f32=96.00MiB speed_ratio=1.003 equivalence=PASS features=6/12 dev=7/7 heldout=6/6 violations=0` (`lowPowerMode=true`, load `4.25->3.38`).
  - Baseline Run 2: `kv500_f32=96.00MiB speed_ratio=1.008 equivalence=PASS features=6/12 dev=7/7 heldout=6/6 violations=0` (`lowPowerMode=true`, load `3.38->4.58`).
  - Corrupt run (1 flipped token ID): `equivalence=FAIL dev=6/7` (exit 1).

## Step 1 — Grow KV cache on demand (Try 1)
- Design: initial KV capacity `min(context, 128)` (`3.00 MiB` f32), doubles on demand up to `context`; `pulse_rebind_kv` rebinds prefill/decode lists in place; `copyBufferToBuffer` preserves live prefix rows; `pushErrorScope("out-of-memory")` + `pushErrorScope("validation")` rolls back cleanly on OOM leaving chat intact; `Capillary.destroy()` explicitly frees all live buffers; worker protocol publishes updated `info()`.
- Result (`tests/locked/pulse-kv-size/run.sh --step1`):
  - `kvLoad_f32=3.00 MiB`, `kv500_f32=12.00 MiB` (peak `15.00 MiB`, extra `3.00 MiB`), `kv1500_f32=48.00 MiB` (single jump, peak `51.00 MiB`, extra `3.00 MiB`), `kv4096_f32=96.00 MiB`.
  - Growth pause: `128->256` ~`9.1 ms` (extra `3.00 MiB`); `256->512` ~`7.2 ms` (extra `6.00 MiB`).
  - Speed vs `150747c`: `steady500=0.983x`, `acrossGrowth=1.031x` (`worstRatio=1.031 <= 1.05`, `lowPowerMode=true`, load `3.88->10.18`).
  - Equivalence: `PASS` (`7/7` dev, `6/6` held-out, bit-exact logits `top64MaxDiff=0`).
  - Features: `11/12` (10/10 Step 1 features pass; only `saved-kv-f32-f16-rule` waits for Step 2).
  - Unit tests: `npm run typecheck`, `npm test` (16/16), `blood check/lint pulse_wasm`, `blood test pulse` (14/14), `blood test vein` (1/1), `tests/unit/pulse/layout.mjs` all pass.

