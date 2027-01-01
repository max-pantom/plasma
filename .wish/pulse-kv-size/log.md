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
  - Committed standalone at `224b2b9`.

## Step 2 — Opt-in f16 KV cache (Try 2)
- Design: `Elem.F16` + `Plan.new_with_kv` in `pulse/src/plan.blood` (generic across layers, KV heads, and `head_dim`, including Qwen3 28×8×128); `pulse_layout` decodes bit 1 of flags for f16 KV (preserving ABI); five f16 KV WGSL kernels in `vein/kernels/` (IDs 37–41: `rope_cache_f16`, `attention_f16`, `attention_64_f16`, `attention_64_prefill_f16`, `attention_64_prefill_subgroups_f16`, accumulating attention/softmax in f32 and clamping KV writes to `[-65504, 65504]`); `f16Kv?: boolean` option (default `false`) in `pulse-wasm/js/pulse.ts` and `@primitive8/pulse` (`LoadOptions`/`CheckOptions`), swapping KV kernel IDs `8,9,30,31,32 -> 37..41` with automatic fallback to f32 if `shader-f16` is unavailable; `"f16-v1"` snapshot identity in `pulse-wasm/js/kv.ts` so f32 and f16 saved chats stay cleanly separated.
- Result (`tests/locked/pulse-kv-size/run.sh --final`):
  - Memory (real GPU storage bytes minus fixed `275.31 MiB` model weights):
    - Default f32: load `3.00 MiB`, short (38 tok) `3.00 MiB`, 500 tok `12.00 MiB` (peak `15.00 MiB`, extra `3.00 MiB`), 1,500 tok `48.00 MiB` (peak `51.00 MiB`, extra `3.00 MiB`), 4,096 tok `96.00 MiB`.
    - Opt-in f16 (`f16Kv: true`): load `1.50 MiB`, 500 tok `6.00 MiB`, 4,096 tok `48.00 MiB`.
  - Speed vs `150747c` (`lowPowerMode=true`, load `13.65->11.22`, alternating pairs):
    - Default f32 steady 500 tok: `618.84 ms` vs `615.54 ms` (`1.0054x`), decode `106.17` vs `104.67 tok/s`.
    - Default f32 across fresh growth (3-turn chat): `1184.09 ms` vs `1436.68 ms` (`0.8242x`).
    - Opt-in f16 steady 500 tok: `620.66 ms` (`1.0083x` vs original), decode `107.64 tok/s`.
    - Worst ratio: `1.0054 <= 1.05`.
  - f16 KV accuracy vs f32 baseline across all 16 prompts (dev + held-out, 313 generated tokens, 10 full-vocab logit checks):
    - First-token top-1 match: `16/16`.
    - Exact greedy answer match: `16/16` (`313/313` tokens identical).
    - Logits vs locked Step 2 tolerances (`top50 <= 0.10`, `maxAbs <= 0.15`, `rmse <= 0.02`, `pearson >= 0.9999`, `regret <= 0.05`): `10/10` pass — worst `top50=0.02581`, `maxAbs=0.02872`, `rmse=0.005719`, `minPearson=0.9999987`, `worstRegret=0`, `anyNonFinite=false`.
    - Composes cleanly with `f16Activations: true` (`prefillPath="f16-activations-subgroups"`).
  - Equivalence (default f32): `PASS` (`7/7` dev, `6/6` held-out, exact IDs/text/logits).
  - Features: `12/12` PASS, `violations=0`.
- Additional regression suites:
  - `npm run typecheck`, `npm test` (16/16), `blood check/lint` (`pulse`, `pulse_wasm`), `blood test pulse` (15/15), `blood test vein` (1/1), `tests/unit/pulse/layout.mjs`: PASS.
  - `tests/unit/vein/run.mjs`: PASS across all 41 pipelines (including all 5 f16 KV kernels & Qwen3 `16q/8kv/128d` geometry, attention max abs error `<= 1.50e-7`).
  - `tests/locked/step2/run.sh`: PASS (`dev=13/13 heldout=7/7 logits=7/7 behaviour=3/3 equivalence=PASS`).
  - `tests/unit/pulse/prefill-switches.mjs`: PASS in both Standard and Experimental Chromium.


