# Pulse prefill speed

## Round 3

Pulse now matches WebLLM's prefill speed at 512 tokens (`0.98x`–`1.01x`, `1497–1516 tok/s`) and reaches `0.85x`–`1.00x` at 128 tokens (`1368–1561 tok/s`, up ~1.4x at 128 and ~1.6x–1.7x at 512 over Round 2), while keeping exact f32 activations (`maxAbsError <= 1.87e-5` in Vein unit tests, `<= 4.7e-5` across all 12 Pulse full-suite prompts). It still misses the `>= 1.2x` prefill and `<= 0.8x` TTFT targets against WebLLM, which uses f16 activations (failing Pulse's unit tolerance).

Three structural changes are kept (all committed on `9218c4f`, `lowpowermode 1`, Apple M4, Chromium `158.0.8127.18`):

1. **Tiled GQA prefill attention for `head_dim = 64`** (`attention_64_prefill`, ID 31; `attention_64_prefill_subgroups`, ID 32; commit `8c88aee`, Try 17). Shares 16-position K and V tiles in workgroup memory across 16 `(token, q_head)` queries of the same KV head with online `exp2` softmax and causal fast-path skipping. Cuts attention at 512 tokens from `91.62 ms` to `16.25 ms` (`5.6x` faster), gaining `+7.9%` at 128 and `+17.6%` at 512.
2. **`32x64` `[K,R]` Q4 prefill matmul with subgroup transpose and parallel pipeline compilation** (IDs 5, 17, 18, 19 and `vein/js/capillary.js`; commit `34d56a7`, Try 18). Doubles token reuse from 32 to 64 tokens per unpacked weight tile (`4R x 4T` per thread in `wg(8,16)`), transposes `codes` to `[K,R]` (`array<vec4<f16>, 256>`) using `subgroupShuffle` across 4-lane quads (cutting 4x redundant quant loads in the subgroup variants IDs 18/19), and compiles pipelines concurrently in `capillary.js`. Cuts matmul time by ~15%, gaining `+9.4%`–`+14.6%` at 128 and `+14.1%`–`+17.0%` at 512.
3. **Fused `ffn_gate + ffn_up + SwiGLU` Q4 prefill kernel** (IDs 20–23; commit `9218c4f`, Try 19). Computes `silu(gate @ x) * (up @ x)` in one pass over shared `vec4<f32>` activations (`32R x 32T`, `wg(8,8)`), eliminating `48` dispatches per batch (`293 -> 245`) and the intermediate `B_GATE`/`B_UP` round trips. Gains `+3.8%` at 128 and `+4.4%` at 512 with zero extra GPU memory.

Try 20 combined four microbenchmark-screened changes (`32x32 wg(8,16)` SwiGLU, `wg(8,8)` 2Q/row subgroup attention, `prefillBatchSize = 256` with pipelining + 1-row `B_GATE`/`B_UP`, and skipping superseded non-f16 shaders at load), but was **reverted** (saved in [tries/20.patch](../.wish/pulse-prefill/tries/20.patch)): interleaved A/B was `+1.27%` at 128 (within noise) and `-0.50%` at 512. Post-mortem profiling showed `batch=256` + pipelining cut outside-GPU time (`15.01 -> 4.51 ms`) and `attention wg(8,8)` cut attention (`16.25 -> 14.48 ms`), but `wg(8,16)` SwiGLU regressed `+16.9 ms` (`146.60 -> 163.51 ms`) across 24 cold-weight layers at `T=256` despite winning `+11.9%` on L2-hot single-layer weights in the microbenchmark.

### Engine profile (before and after Round 3)

Measured with GPU timestamp queries (`lowpowermode 1`, Apple M4, Chromium `158.0.8127.18`): baseline `0f4abce` (tied model + merged decode attention + 128-token batch) vs final `9218c4f` (Try 19).

| Component | Baseline p128 (`0f4abce`) | Final p128 (`9218c4f`) | Baseline p512 (`0f4abce`) | Final p512 (`9218c4f`) |
|---|---:|---:|---:|---:|
| Plain TTFT (median) | 148.5 ms (862 tok/s)* | 76.23 ms (1679 tok/s) | 476.68 ms (1074 tok/s) | 311.62 ms (1643 tok/s) |
| Whole-batch GPU sum | 135.20 ms | 75.30 ms | 470.81 ms | 300.88 ms |
| Outside GPU (host/queue) | 4.01 ms | 1.56 ms | 7.60 ms | 15.01 ms |
| Q4 prefill matmul (non-FFN-gate/up) | 161.87 ms (all 7 proj) | 34.21 ms (Q/K/V/O/down) | 437.32 ms (all 7 proj) | 133.37 ms (Q/K/V/O/down) |
| Fused Q4 SwiGLU (gate+up+act) | 1.70 ms (`swiglu` only) | 36.96 ms (49.1%) | 7.21 ms (`swiglu` only) | 146.60 ms (48.7%) |
| Attention | 13.50 ms (`attention_64`) | 1.44 ms (1.9%) | 91.62 ms (`attention_64`) | 16.25 ms (5.4%) |
| RMSNorm + RoPE + logits head | 2.88 ms | 2.36 ms | 4.79 ms | 4.65 ms |
| Dispatches per batch | 293 | 245 | 289×3 + 293 | 241×3 + 245 |
| Whole-GPU effective TFLOP/s | 0.678 | 1.217 | 0.778 | 1.218 |

\*Baseline profile's p128 run experienced transient contention (`148.5 ms`); clean interleaved A/B put `0f4abce` at `95.71 ms (1337.4 tok/s)` for p128 and `429.08 ms (1193.3 tok/s)` for p512.

### Locked scoreboard, round 3

Two runs of `sh bench/step2/run.sh --tools plasma,webllm` at commit `9218c4f` (`2026-12-27`, `lowpowermode 1`, five timed rounds each, alternating engines, both `equivalence=PASS`). Load averages: Run 1 start `2.48 2.74 2.45` (`15:41 UTC`), Run 2 `2.9 -> 2.3` (`15:45 UTC`); the harness marks both **provisional**. Note: Run 2 overwrote `build/step2/results/report.json`, so Run 1's prefill tok/s figures are derived from its logged integer per-round TTFT ms (`128000 / ttft`, `512000 / ttft`) and Run 1's peak footprint / solo samples were not separately archived.

| Metric | Run | Plasma | WebLLM | Ratio | Target |
|---|---|---:|---:|---:|---|
| Prefill, 128 (tok/s) | 1 | ~1561 (1320–1829) | ~1561 (1347–1730) | ~1.00x | >= 1.2x Miss |
| Prefill, 128 (tok/s) | 2 | 1368 (1314–1638) | 1608 (1498–1681) | 0.85x | >= 1.2x Miss |
| TTFT, 128 (ms) | 1 | 82 (70–97) | 82 (74–95) | 1.00x | <= 0.8x Miss |
| TTFT, 128 (ms) | 2 | 94 (78–97) | 80 (76–85) | 1.18x | <= 0.8x Miss |
| Decode, 128 (tok/s) | 1 | 140.4 (129.0–147.2) | 78.5 (66.6–82.9) | 1.79x | >= 1.2x Met |
| Decode, 128 (tok/s) | 2 | 141.3 (131.8–149.5) | 81.1 (72.2–82.7) | 1.74x | >= 1.2x Met |
| Prefill, 512 (tok/s) | 1 | ~1497 (1309–1620) | ~1476 (1399–1759) | ~1.01x | >= 1.2x Miss |
| Prefill, 512 (tok/s) | 2 | 1516 (1410–1584) | 1545 (1362–1665) | 0.98x | >= 1.2x Miss |
| TTFT, 512 (ms) | 1 | 342 (316–391) | 347 (291–366) | 0.99x | <= 0.8x Miss |
| TTFT, 512 (ms) | 2 | 338 (323–363) | 331 (308–376) | 1.02x | <= 0.8x Miss |
| Decode, 512 (tok/s) | 1 | 129.6 (120.5–130.9) | 70.1 (63.4–70.8) | 1.85x | >= 1.2x Met |
| Decode, 512 (tok/s) | 2 | 129.6 (115.4–130.7) | 66.0 (63.1–70.3) | 1.96x | >= 1.2x Met |
| Cold load / ready (ms) | 1 | 1383 / 1452 | 1194 / 1830 | 1.16x / 0.79x | — |
| Cold load / ready (ms) | 2 | 1427 / 1492 | 1201 / 1827 | 1.19x / 0.82x | — |
| Peak footprint (MB) | 2 | 720.1 (450.8 above blank) | 1256.7 (991.8 above blank) | 0.57x (0.45x) | <= 0.8x Met |
| Engine gzip (MB) | 2 | 0.3 | 3.1 | 0.10x | <= 1 MB Met |

Run 2 solo browser medians (prefill tok/s / TTFT ms): Plasma `1457 / 87.8` at 128 and `1555 / 329.2` at 512; WebLLM `1811 / 70.7` at 128 and `2046 / 250.3` at 512. As in Round 2, WebLLM runs faster solo than in the alternating session.

| Try | Decision | Prefill 128 (tok/s) | Prefill 512 (tok/s) | TTFT 128 (ms) | TTFT 512 (ms) | Decode 128 (tok/s) | GPU MB |
|---|---|---:|---:|---:|---:|---:|---:|
| 17. Tiled GQA prefill attention (`head_dim=64`) | Kept (`8c88aee`) | 1337.4 → 1442.5 (+7.9%) | 1193.3 → 1402.7 (+17.6%) | 95.7 → 88.7 | 429.1 → 365.0 | 145.9 → 145.4 | 372.4 → 372.4 |
| 18. `32x64` `[K,R]` Q4 matmul + subgroup transpose + parallel compile | Kept (`34d56a7`) | 1403.8 → 1608.5 (+14.6%) | 1363.0 → 1594.9 (+17.0%) | 91.2 → 79.6 | 375.7 → 321.0 | 144.3 → 145.6 | 372.4 → 372.4 |
| 19. Fused `ffn_gate + ffn_up + SwiGLU` Q4 prefill | Kept (`9218c4f`) | 1632.7 → 1694.1 (+3.8%) | 1593.7 → 1663.4 (+4.4%) | 78.4 → 75.6 | 321.3 → 307.8 | 139.4 → 141.0 | 372.4 → 372.4 |
| 20. `wg(8,16)` SwiGLU + `wg(8,8)` attn + `batch=256` pipe + skip | Reverted (`tries/20.patch`) | 1655.1 → 1676.2 (+1.3%) | 1632.7 → 1624.6 (-0.5%) | 77.3 → 76.4 | 313.6 → 315.2 | 139.3 → 138.5 | 372.4 → 372.4 |

Verification on final commit `9218c4f`:

```
ok: check
ok: 0 lint findings
ok listed=0 picked=46 executed=46 passed=46 failed=0 skipped=0 refused=0
tests/unit/vein/run.sh: PASS (all 26 kernels; matmul_q4_prefill_f16_subgroups max 2.04e-6, matmul_q4_prefill_swiglu_f16_subgroups max 1.87e-5, attention_64_prefill_subgroups max 1.43e-7)
tests/locked/step2/run.sh (default, no-f16, no-subgroups, both-off): correctness=PASS dev=13/13 heldout=7/7 logits=7/7 behaviour=3/3 near_ties=1/8 equivalence=PASS (all 4)
tests/unit/pulse/run.sh --full [--no-f16] [--subgroups] [--split]: integration suite passed (tiedOutput false & true on all 4; chat-translate 12/12 untied, 18/18 tied; max logits error 0.000019–0.000024)
tests/unit/pulse/tied.sh: tied output: all checks passed
bench/step2/run.sh --tools plasma,webllm (Run 1): metric=decode_ratio_vs_webllm:1.79x equivalence=PASS
bench/step2/run.sh --tools plasma,webllm (Run 2): metric=decode_ratio_vs_webllm:1.74x equivalence=PASS
```

### What now limits prefill and what it would take to reach `>= 1.2x` WebLLM

At `9218c4f`, 93%–94.5% of GPU time is inside the two Q4 matrix-multiply kernels (`matmul_q4_prefill_f16_subgroups` 44%–45% and `matmul_q4_prefill_swiglu_f16_subgroups` 49%), sustaining `1.22 TFLOP/s` whole-GPU (`~1.5–1.6 TFLOP/s` on FFN projections) in pure FP32 arithmetic under `lowpowermode 1`. Inspecting Tint's generated Metal confirmed zero workgroup bounds clamps on `codes[]` and `activations[]`. WebGPU's 8-storage-buffer limit blocks QKV fusion across separate weight/bias/output buffers.

To reach `>= 1.2x` WebLLM (`~1930+ tok/s` alternating, `~2450+ tok/s` solo):
1. **Standardized WebGPU `subgroup_matrix` (`simdgroup_matrix` on Apple Silicon)** — the only path to 2x–4x higher matmul throughput in standard browser WebGPU without losing f32 accumulation precision (still experimental/flagged in Chromium today).
2. **Permitting `f16` activations (or pre-scaled `f16` weight products)** — WebLLM's primary structural advantage (halves activation TG/register bandwidth and enables native dual-issue `half` FMAs on Apple M4), but currently violates Pulse's strict unit tolerance (`matrix = [5e-4, 2e-5]`).
3. **Incremental ~4%–5% win already verified in profiling**: landing the non-SwiGLU half of Try 20 (`prefillBatchSize = 256` with 512-token pipelining, 1-row `B_GATE`/`B_UP` sizing, `attention_64_prefill_subgroups` `wg(8,8)`, and skipping superseded non-f16 shader compiles) without `wg(8,16)` SwiGLU saves `~13 ms` at p512 (`~300 ms`, `~1700 tok/s`) at zero memory cost.

---

## Round 2

Pulse now reads prompts at about twice the round-1 rate. It still misses both targets against WebLLM.

Three changes are kept:

1. **Exact integer weight codes in f16** (`matmul_q4_prefill_f16`, kernel 17, needs `shader-f16`). A Q4_0 weight is `(nibble - 8)` times one scale per 32 columns. The codes are exact in f16, so the shared workgroup panel holds them at half the size and each 32-column partial sum is scaled once in f32. No weight or activation is rounded. In the unit suite its largest error is 2.0e-6 (f32 kernel 3.7e-6), and in the 12-prompt engine suite 2.0e-5 (f32 3.9e-5).
2. **128 prompt tokens per submission** instead of 32, or the context length if that is shorter. This keeps more workgroups in each dispatch. Cancellation and UI yields now happen every 128 tokens, about 0.1 s of GPU work on this M4.
3. **The column loop unrolled by hand**, in both kernels. A small gain (2 to 5% on the f32 kernel).

Devices without `shader-f16` run the f32 kernel. `load({ f16: false })` forces it.

What was tried and dropped: f16 activations or scaled f16 weights (errors above the unit tolerance, or larger than needed), packed nibbles in workgroup memory, dot-product panels, wider and double-buffered blocks, pipelined submissions. See the [try log](../.wish/pulse-prefill/log.md).

### Locked scoreboard, round 2

Two runs of `bench/step2/run.sh --tools plasma,webllm` at commit `90e7487`, five timed rounds each, alternating engines. Load average 2.4 → 2.7 in run 1 and 3.6 → 3.3 in run 2; the harness marks both **provisional**. Both are shown because they differ by up to 29% on single cells. Medians with min–max.

| Metric | Run | Plasma | WebLLM | Ratio | Target |
|---|---|---:|---:|---:|---|
| Prefill, 128 | 1 | 1164 (941–1392) | 1607 (1318–1733) | 0.72x | >= 1.2x Miss |
| Prefill, 128 | 2 | 1138 (956–1383) | 1395 (1101–1640) | 0.82x | >= 1.2x Miss |
| TTFT, 128 | 1 | 110 (92–136) | 80 (74–97) | 1.38x | <= 0.8x Miss |
| TTFT, 128 | 2 | 113 (93–134) | 92 (78–116) | 1.23x | <= 0.8x Miss |
| Decode, 128 | 1 | 98.2 (85.6–99.8) | 76.0 (67.4–78.6) | 1.29x | >= 1.2x Met |
| Decode, 128 | 2 | 96.6 (93.3–100.4) | 75.8 (71.5–83.2) | 1.27x | >= 1.2x Met |
| Prefill, 512 | 1 | 881 (751–935) | 1415 (1318–2019) | 0.62x | >= 1.2x Miss |
| Prefill, 512 | 2 | 926 (867–953) | 1830 (1405–1976) | 0.51x | >= 1.2x Miss |
| TTFT, 512 | 1 | 581 (548–681) | 362 (254–388) | 1.61x | <= 0.8x Miss |
| TTFT, 512 | 2 | 553 (537–591) | 280 (259–364) | 1.98x | <= 0.8x Miss |
| Decode, 512 | 1 | 71.4 (69.5–72.7) | 67.8 (65.6–72.0) | 1.05x | >= 1.2x Miss |
| Decode, 512 | 2 | 71.8 (71.3–72.7) | 68.7 (67.7–70.3) | 1.04x | >= 1.2x Miss |
| Cold load, ms | 1 | 1998 | 1139 | 1.75x | — |
| Peak footprint, MB | 1 | 839.9 | 1258.3 | 0.67x | <= 0.8x Met |
| Cold load, ms | 2 | 1798 | 1194 | 1.51x | — |
| Peak footprint, MB | 2 | 855.5 | 1264.4 | 0.68x | <= 0.8x Met |

The same runs also time each engine alone in its browser (prefill tok/s / TTFT ms). WebLLM is faster there than in the alternating session, so the real gap may be larger than the scoreboard's:

| Run | Engine | 128 | 512 |
|---|---|---:|---:|
| 1 | plasma | 1206 / 106 | 975 / 525 |
| 1 | webllm | 1951 / 66 | 1807 / 283 |
| 2 | plasma | 1047 / 122 | 921 / 556 |
| 2 | webllm | 1706 / 75 | 1920 / 267 |

Against round 1's final (635 and 570 tok/s), Pulse reads 1.8x as fast at 128 tokens and 1.5x to 1.6x at 512. Cold load was higher than round 1's 1716 ms in both runs; interleaved A/B loads of the old and new engine were equal (about 1.8 s), so these changes are not the cause. The larger batch adds about 7 MB of GPU buffers (computed); peak footprint did not move beyond noise.

| Change (interleaved A/B, fresh browsers) | 128 | 512 |
|---|---:|---:|
| Unrolled f32 loop | 708 → 740 | 599 → 618 |
| f16 integer codes | 740 → 1088 | 618 → 806 |
| 128-token submissions | 1069 → 1339 | 785 → 973 |

The alternating benchmark's Plasma prefill (1138–1164 at 128) is below the A/B figure (about 1340). The cause was not isolated.

Verification on the final kernels and engine:

```
correctness=PASS dev=13/13 heldout=7/7 logits=7/7 behaviour=3/3 near_ties=0/8  (subgroups on/off x f16 on/off, and the default engine)
tests/unit/vein: PASS, matmul_q4_prefill 12 cases max 3.7e-6, matmul_q4_prefill_f16 12 cases max 2.0e-6
tests/unit/pulse --full [--no-f16] [--subgroups] [--split]: chat-translate 12/12, max logits error 2.0e-5 (f16), 4.0e-5 (f32)
tests/unit/pulse --demo: Cached reload passed
blood check: ok; blood lint: 0 findings; blood test: passed=45 failed=0
```

### Where the remaining time goes

The matmul alone reaches about 1.0 TFLOP/s in the microbenchmark, up from about 0.6, against an f32 peak of roughly 4 TFLOP/s by hardware arithmetic. Neither barrier count nor host round trips are the limit. A helper function or a plain loop in the inner step costs much of the speed, which suggests that code generation and register use bound the kernel more than memory does; this is an inference, not a measurement. f16 activations would add 7 to 20% and fail the unit tolerance. At 512 tokens, attention (a separate wish) takes a growing share.

---

## Round 1

Pulse cleared the 2× provisional-baseline prefill rung at both prompt lengths. It missed the prefill and TTFT targets against WebLLM. Tuning stopped when the wider attention tile and the wider matmul register tile both failed to deliver a useful gain.

Five timed rounds after warm-up, alternating engines in one Chromium 158.0.8127.18 session. Cold load and footprint were sampled in separate browser sessions. The paired run's 1-, 5- and 15-minute load averages were 2.40, 2.13, 2.34 at start and 2.34, 2.13, 2.32 at end. The shared machine lock excluded concurrent Plasma benchmark jobs. Desktop and OS activity could still affect timings. The harness ran on Apple M4, 16 GiB, macOS 27.0.1, engine commit `083e411`.

## Final locked scoreboard

Throughput is tokens per second and latency is in milliseconds. Values are medians with min–max in parentheses when sampled repeatedly. Ratios are Plasma divided by WebLLM.

| Metric | Plasma | WebLLM | Ratio | Target |
|---|---:|---:|---:|---|
| Prefill, 128 | 635.0 (618.9–741.9) | 1472.6 (1242.7–1589.0) | 0.43x | >= 1.2x, Miss |
| TTFT, 128 | 201.6 (172.5–206.8) | 86.9 (80.6–103.0) | 2.32x | <= 0.8x, Miss |
| Decode, 128 | 96.3 (86.5–98.3) | 78.6 (73.1–81.4) | 1.23x | — |
| Prefill, 512 | 569.8 (528.4–593.1) | 1469.2 (1383.9–1931.6) | 0.39x | >= 1.2x, Miss |
| TTFT, 512 | 898.6 (863.2–968.9) | 348.5 (265.1–370.0) | 2.58x | <= 0.8x, Miss |
| Decode, 512 | 71.1 (70.9–71.3) | 68.4 (64.6–69.4) | 1.04x | — |
| Cold load | 1716.2 (1704.6–1723.2) | 1141.4 (1122.8–1159.0) | 1.50x | — |
| Cold ready | 1898.1 (1881.2–1898.2) | 1779.7 (1775.3–1823.8) | 1.07x | — |
| Peak footprint, MB | 856.0 | 1257.8 | 0.68x | <= 0.8x, Met |
| Engine gzip, MB | 0.280 | 3.053 | 0.09x | — |
| Weights, MB | 428.730 | 277.996 | 1.54x | — |

[Benchmark protocol](step-2-bench.md) · [Provisional baseline](step-2-baseline.md)

## Profile and tuning

The original GPU trace put Q4 prefill matmul at about 149–150 effective GFLOP/s and 97% / 90% of kernel-attributed time for the 128- and 512-token prompts. CPU work and queue overhead were small. Attention grew with prefix length. [Baseline profile](step-2-prefill-profile.md)

The kept shader uses cooperative f32 tiles to reuse each unpacked Q4 weight across 32 tokens, and each lane uses its weight vector for two token accumulators. Re-profiling after try 2 found Q4 projection throughput of about 480 and 486 effective GFLOP/s at 128 and 512 tokens, respectively. Summed whole-batch GPU spans were 169 and 812 ms. At 512 tokens the split trace still attributed about 754 ms to layer projections and 223 ms to attention. Queue wait outside the measured GPU spans was about 21 ms. Summed per-dispatch intervals can overlap, so they support ranking rather than a wall-time decomposition. [Register tiling background](https://docs.nvidia.com/cutlass/4.8.1/media/docs/cpp/efficient_gemm.html)

Try 2 had an apparent cold-load and footprint increase in its first comparison. Five additional interleaved cold pairs lowered median load from 1920.2 to 1868.2 ms. The median paired footprint change was +4.8 MB, with a median absolute deviation of 39.6 MB. The final locked peak is a separate single-session sample.

Each row compares the previous kept engine to one candidate using the locked workload, adapter and timing code in paired sessions. Prefill and decode are tok/s, TTFT and load are ms, and peak footprint is MB. The run record lists the individual guard rechecks and variability.

| Try | Decision | Prefill 128 | Prefill 512 | TTFT 128 | TTFT 512 | Decode 128 | Decode 512 | Load | Peak |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. Share f32 Q4 tiles across 16 tokens | Kept | 230.8 → 443.2 | 226.2 → 408.3 | 554.7 → 288.8 | 2264.0 → 1253.9 | 94.1 → 97.3 | 70.3 → 71.1 | 1881.6 → 1844.5 | 897.6 → 858.8 |
| 2. Two f32 token accumulators per lane | Kept | 429.4 → 639.8 | 417.6 → 605.8 | 298.1 → 200.1 | 1226.0 → 845.2 | 98.5 → 98.4 | 72.9 → 72.8 | 2009.1 → 2283.7 | 907.8 → 974.2 |
| 3. Widen the prefill attention softmax tile to 32 positions | Reverted | 622.8 → 525.1 | 557.0 → 577.6 | 205.5 → 243.8 | 919.3 → 886.4 | 90.3 → 89.4 | 67.7 → 70.0 | 1821.0 → 1748.6 | 895.7 → 967.1 |
| 4. Widen the matmul register tile to four tokens by eight rows | Reverted | 683.0 → 675.6 | 602.1 → 602.1 | 187.4 → 189.5 | 850.3 → 850.4 | 98.8 → 97.0 | 71.9 → 71.3 | 1754.1 → 1761.3 | 957.0 → 876.3 |

[Try log](../.wish/pulse-prefill/log.md) · [Structured runs](../.wish/pulse-prefill/runs.json) · [Visual report](../.wish/pulse-prefill/report.html)

## Verification

```
correctness=PASS dev=13/13 heldout=7/7 logits=7/7 behaviour=3/3 near_ties=0/8 engine=/repo/build/step2/subgroups-on.js equivalence=PASS
correctness=PASS dev=13/13 heldout=7/7 logits=7/7 behaviour=3/3 near_ties=0/8 engine=/repo/build/step2/subgroups-off.js equivalence=PASS
PASS {"embedding_q4":{"cases":6,"maxAbsError":0},"matmul_q4_decode":{"cases":6,"maxAbsError":8.912174962460995e-7},"matmul_q4_decode_subgroups":{"cases":6,"maxAbsError":1.6926787793636322e-7},"matmul_q4_prefill":{"cases":12,"maxAbsError":0.0000037432764656841755},"embedding_q8":{"cases":4,"maxAbsError":0},"matmul_q8_decode":{"cases":4,"maxAbsError":0.000009196422254831305},"matmul_q8_decode_subgroups":{"cases":4,"maxAbsError":0.000006045884219929576},"matmul_q8_prefill":{"cases":8,"maxAbsError":0.000019195107597624883},"rmsnorm":{"cases":4,"maxAbsError":1.0149169993312057e-7},"bias_add":{"cases":4,"maxAbsError":2.384185791015625e-7},"swiglu":{"cases":4,"maxAbsError":7.689750942674323e-7},"residual_add":{"cases":4,"maxAbsError":2.384185791015625e-7},"rope_cache":{"cases":7,"maxAbsError":0.0012452006340026855},"attention":{"cases":7,"maxAbsError":1.5402685216159284e-7},"select_tiles":{"cases":5,"maxAbsError":0},"select_merge":{"cases":5,"maxAbsError":0}}
Context-limit, partial-batch and single-token prompts passed
chat-translate 12/12; max logits error by batch [1,7,19,32]: 0.000039, 0.000039, 0.000039, 0.000039
  decodeTokensPerSec: 96.15384615414565,
Context-limit, partial-batch and single-token prompts passed
chat-translate 12/12; max logits error by batch [1,7,19,32]: 0.000040, 0.000040, 0.000040, 0.000040
  decodeTokensPerSec: 109.62821735044099,
ok: check
ok: 0 lint findings
ok listed=0 picked=45 executed=45 passed=45 failed=0 skipped=0 refused=0
golden: 14632 checks, 0 mismatches, 1 large cases skipped (reference error)
errors: 16 cases, 0 failures
batch parity: 0 mismatches
differential: 1200000 comparisons, 0 mismatches
wasm parity: 8916 comparisons, 0 mismatches
ALL LOCKED TESTS PASSED
correctness=PASS dev=13/13 heldout=7/7 logits=7/7 behaviour=3/3 near_ties=0/8 engine=/repo/pulse-wasm/js/pulse.js equivalence=PASS
metric=decode_ratio_vs_webllm:1.23x
metric=decode_ratio_vs_webllm:1.23x equivalence=PASS
```

Cell passed with one large regex reference error. The locked test recorded a successful Plasma round trip for that case.

Both locked paths were checked against `24c69216ff20723bc020438e619d3e9c7c72a621`. The held-out totals came from the locked runner. Browser processes used fresh profiles and the benchmark rebuilt the WASM. The source audit checked fixture names, benchmark paths and tolerances.

For a separate review, inspect the branch diff from the lock commit, the locked proof and the try log. Check prompt-independent dispatch, tolerances, cold reproduction and the guard comparisons.
