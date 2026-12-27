# Pulse prefill speed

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
