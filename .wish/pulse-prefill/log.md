| # | idea | polish or rethink | before -> after | equivalence | kept |
|---|---|---|---|---|---|---|
| 1 | Share f32 Q4 tiles across 16 tokens | rethink | 230.8 → 443.2 tok/s | PASS | kept |
| 2 | Two f32 token accumulators per lane | polish | 429.4 → 639.8 tok/s | PASS | kept |
| 3 | Widen the prefill attention softmax tile to 32 positions | rethink | 622.8 → 525.1 tok/s | PASS | reverted |
| 4 | Widen the matmul register tile to four tokens by eight rows | polish | 683.0 → 675.6 tok/s | PASS | reverted |

**Try 1.** Sharing both operands should cut redundant reads and unpacking enough to materially raise throughput. TTFT fell 554.7 → 288.8 ms at 128 and 2264.0 → 1253.9 ms at 512. Prefill at 512 rose 226.2 → 408.3 tok/s. Decode rose 94.1 → 97.3 tok/s at 128 and 70.3 → 71.1 tok/s at 512. Peak footprint fell 897.6 → 858.8 MB and load fell 1881.6 → 1844.5 ms. Prefill rose 92% at 128 and 81% at 512, with overlapping decode and cold load ranges and lower sampled peak footprint. Locked proof passed both modes and Vein and Pulse passed.

**Try 2.** Reusing each weight vector for two outputs should reduce shared-memory reads and raise throughput on full tiles. 128 tokens, prefill 429.4 → 639.8 tok/s, TTFT 298.1 → 200.1 ms, decode 98.5 → 98.4 tok/s. 512 tokens, prefill 417.6 → 605.8 tok/s, TTFT 1226.0 → 845.2 ms, decode 72.9 → 72.8 tok/s. Peak 907.8 → 974.2 MB, load 2009.1 → 2283.7 ms. Every speed pair improved prefill at both lengths. The five-pair guard recheck measured cold load 1920.2 → 1868.2 ms and median paired peak difference +4.8 MB with 39.6 MB median absolute deviation. Peak observations spanned 875.4–967.6 MB before and 851.7–953.0 MB after. This puts the apparent cold-load and footprint regressions from the first comparison within observed variation.

**Try 3.** A larger key tile and parallel exponentiation should reduce barrier overhead, especially at 512 tokens. 128 tokens, prefill 622.8 → 525.1 tok/s, TTFT 205.5 → 243.8 ms, decode 90.3 → 89.4 tok/s. 512 tokens, prefill 557.0 → 577.6 tok/s, TTFT 919.3 → 886.4 ms, decode 67.7 → 70.0 tok/s. Peak 895.7 → 967.1 MB, load 1821.0 → 1748.6 ms. The 512-token median gained 4%, with one paired loss and wide spread. The 128-token median fell 16%. This did not meet the speed gates despite passing equivalence.

**Try 4.** More output values per lane should improve weight and activation reuse and increase arithmetic intensity. 128 tokens, prefill 683.0 → 675.6 tok/s, TTFT 187.4 → 189.5 ms, decode 98.8 → 97.0 tok/s. 512 tokens, prefill 602.1 → 602.1 tok/s, TTFT 850.3 → 850.4 ms, decode 71.9 → 71.3 tok/s. Peak 957.0 → 876.3 MB, load 1754.1 → 1761.3 ms. The 128-token median fell 1.1% and the 512-token median was flat. This follows the unsuccessful attention experiment, so the round stops after two distinct approaches failed to deliver a useful gain.

## Round 2

Provisional medians on the shared Apple M4, Chromium 158.0.8127.18, physical Metal. Each comparison ran the locked public p128 and p512 workloads with 128 generated tokens after warm-up in separate fresh browsers, then reversed the order. Peak MB includes the browser tree. See runs.json for ranges. All screening candidates compare with round 1 unless indicated. Only the final five-run scoreboard is a locked benchmark.

|Try|Change|Prefill 128 / 512 (tok/s)|TTFT 128 / 512 (ms)|Decode 128 / 512 (tok/s)|Peak MB / load ms|Locked / Vein / Pulse|Decision|
|---|---|---|---|---|---|---|---|
|5|Half precision shared panels|671.4 / 589.1 → 1081.4 / 776.4|190.7 / 869.3 → 118.4 / 659.6|88.8 / 69.1 → 88.7 / 67.4|934.9 / 1831 → 928.4 / 1729|PASS / FAIL / PASS|Rejected for numerical error.|
|6|Eight tokens per lane with private Q4 unpack|671.4 / 589.1 → 351.4 / 321.7|190.7 / 869.3 → 364.2 / 1591.7|88.8 / 69.1 → 97.5 / 72.2|934.9 / 1831 → 883.8 / 1989|PASS / PASS / PASS|Reverted after screening.|
|7|Broadcast activation columns with subgroupShuffle|688.2 / 592.0 → 299.7 / 279.3|186.0 / 865.1 → 427.2 / 1833.2|97.6 / 67.2 → 96.3 / 68.8|935.8 / 1785 → 876.9 / 2008|PASS / PASS / FAIL|Rejected for numerical error.|

**5.** Smaller panels should lower memory traffic but may round dequantized products. Rejected for numerical error.

**6.** Removing both barriers should offset duplicate activation reads. Reverted after screening.

**7.** One activation per lane per token should reduce global loads. Rejected for numerical error.

## Round 2, continued

Tries 8 to 13 were measured by the previous builder (its sessions, its same-session baseline; decision text for 12 and 13 is from its handover). Tries 14 to 16 and the re-measurement of 8 are by the second builder. Same machine and browser. Kernels of 8 to 13 are saved as tries/N.patch against the round-1 shader. That builder also generated three variants (its 14 to 16) that it never measured; they are not counted and the numbers are reused here.

|Try|Change|Prefill 128 / 512 (tok/s)|TTFT 128 / 512 (ms)|Decode 128 / 512 (tok/s)|Peak MB / load ms|Equivalence|Decision|
|---|---|---|---|---|---|---|---|
|8|Unroll the f32 column loop by hand|708 → 740 / 598.5 → 618|180.5 → 173 / 856 → 829|97.9 → 98.3 / 71.7 → 71.7|925 → 908 / 1810 → 1801|PASS|kept|
|9|4x4 outer products with vec4 shared panels, f32|688.2 → 767.9 / 592 → 619.1|186 → 166.7 / 865.1 → 827.1|97.6 → 95.6 / 67.2 → 71.5|935.8 → 878.8 / 1785 → 1778|NA|not kept|
|10|f16 scaled weights, f32 activations|664.3 → 998.4 / 577.3 → 758.1|192.9 → 128.2 / 887.8 → 675.4|93.4 → 95.8 / 71.1 → 71.4|898.2 → 948.8 / 1812.4 → 1750.6|NA|not kept|
|11|Exact Q4 integer codes in f16, f32 scale once per 32-column block|664.3 → 949.3 / 577.3 → 740.1|192.9 → 134.8 / 887.8 → 691.8|93.4 → 95.3 / 71.1 → 71.2|898.2 → 891.3 / 1812.4 → 1745.6|NA|not kept|
|12|Previous builder variant (tries/12.patch)|666.1 → 679.2 / 575.6 → 587.8|192.4 → 189.9 / 889.9 → 871.2|90.1 → 88.6 / 67.1 → 67.5|910.4 → 894 / 1772.8 → 1788.8|NA|not kept|
|13|Previous builder variant (tries/13.patch)|666.1 → 638.2 / 575.6 → 539.6|192.4 → 200.6 / 889.9 → 949|90.1 → 89.5 / 67.1 → 66.8|910.4 → 912.6 / 1772.8 → 1784.9|NA|not kept|
|14|Exact integer codes in f16 panels, unrolled (kernel 17, shader-f16)|740 → 1088 / 618 → 806|173 → 118 / 829 → 635|98.3 → 98.2 / 71.7 → 71.6|872 → 870 / 1811 → 1800|PASS|kept|
|15|Keep one batch queued behind the running one|1080 → 1105 / 799 → 808|118 → 116 / 641 → 634|98.1 → 98.1 / 71.7 → 71.6|934 → 964 / 1791 → 1763|NA|not kept|
|16|128 prompt tokens per submission instead of 32|1069 → 1339 / 785 → 973|120 → 95 / 653 → 527|97.2 → 96.9 / 71.2 → 71.6|902 → 920 / 1818 → 1786|PASS|kept|

**8.** The compiler may not unroll the loop. Kept: +4% at 128 and +2 to 5% at 512 in every paired ordering on re-measurement (the previous builder saw +16% and +9%). Decode, memory and load unchanged.

**9.** Fewer, wider workgroup loads. Not kept: no clear gain over try 8. Equivalence not run.

**10.** Halving the weight panel keeps most of try 5 without f16 activations. Not kept: rounds every weight; microbenchmark differs from f32 by up to 2.4e-3, against 1e-5 for exact codes.

**11.** Same traffic saving as try 10 with no weight rounding. Carried into try 14 (not committed on its own; equivalence run there).

**12.** Further tuning of the f32 tile. Reverted: noisy, no gain.

**13.** Further tuning of the f32 tile. Reverted: slower at 512.

**14.** Faster by about half again, with error at f32 level. Kept: +47% at 128 and +30% at 512. Unit largest error 2.0e-6 (f32 kernel 3.7e-6). Devices without shader-f16 keep kernel 5.

**15.** Host round trips between batches leave the GPU idle. Reverted: within 1% at batch 32 and 128, so round trips are not the cost.

**16.** More workgroups per dispatch keep the GPU occupied. Kept: +23 to 26% at 128 and +20 to 22% at 512. 256 and 512 tokens add under 5% more and lengthen the uninterruptible submission. Clamped to the context length.

### Microbenchmark screens (not counted as tries)

tests/unit/vein/prefill.mjs, matmul alone, one 32-token batch, FFN projections, GFLOP/s. Numbers move by 20% or more between runs, so only large differences count. Shipped f32 loop about 580 to 640; exact f16 codes 930 to 980; unrolled, 950 to 1200.

- f32 integer panel: no gain over the f32 loop (the saving is the f16 size, not the scaling).
- Packed nibbles in workgroup memory (no f16 needed), 2 or 4 tokens per lane, 32 or 64 rows: 420 to 780, slower.
- vec4 panels with dot products: 830 to 960; 4 tokens per lane and 64-row tiles slower.
- Two Q4 blocks per barrier, or double buffering: no gain. Barriers are not the limit.
- f16 activations: 7 to 20% faster than f32 activations, difference from f32 up to 2.7e-3. Not pursued (fails the unit rule).
- The unrolled step as a helper function: 4x slower, with or without pointer arguments. It is written out inline.
