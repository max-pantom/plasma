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

## Round 3

Final round on Apple M4, Chromium `158.0.8127.18` (physical Metal, `lowpowermode 1`), starting from `0f4abce` (tied model + merged decode attention + 128-token batch). Each try was compared against the previous kept engine in 5- or 7-round interleaved A/B (`build/ab-prefill.mjs`), alternating engines on `p128` and `p512` prompts plus 24-token decode check, followed by full equivalence checks when kept.

|Try|Change|Prefill 128 / 512 (tok/s)|TTFT 128 / 512 (ms)|Decode 128 (tok/s)|GPU MB / load ms|Equivalence|Decision|
|---|---|---|---|---|---|---|---|
|17|Tiled GQA prefill attention for `head_dim=64` (IDs 31, 32)|1337.4 → 1442.5 / 1193.3 → 1402.7|95.7 → 88.7 / 429.1 → 365.0|145.9 → 145.4|372.4 → 372.4 / 878 → 839|PASS|kept (`8c88aee`)|
|18|`32x64` `[K,R]` Q4 matmul with `subgroupShuffle` transpose + parallel pipeline compile (IDs 5, 17, 18, 19)|1403.8 → 1608.5 / 1363.0 → 1594.9|91.2 → 79.6 / 375.7 → 321.0|144.3 → 145.6|372.4 → 372.4 / 907 → 1407 (recheck 849 → 857)|PASS|kept (`34d56a7`)|
|19|Fused `ffn_gate + ffn_up + SwiGLU` Q4 prefill kernel (IDs 20–23)|1632.7 → 1694.1 / 1593.7 → 1663.4|78.4 → 75.6 / 321.3 → 307.8|139.4 → 141.0|372.4 → 372.4 / 887 → 861|PASS|kept (`9218c4f`)|
|20|`wg(8,16)` SwiGLU + `wg(8,8)` attn + `batch=256` pipe + 1-row `B_GATE`/`B_UP` + skip non-f16|1655.1 → 1676.2 / 1632.7 → 1624.6|77.3 → 76.4 / 313.6 → 315.2|139.3 → 138.5|372.4 → 372.4 / 901 → 1244|NA|reverted (`tries/20.patch`)|

**17.** Tiling K and V in workgroup memory across 16 `(token, q_head)` queries per KV head should cut attention from 92 ms to <20 ms at 512 tokens. Kept (`8c88aee`): `+7.9%` at 128 and `+17.6%` at 512, zero memory change, all checks PASS.

**18.** Doubling token reuse to `32x64` (`4R x 4T` in `wg(8,16)`), transposing `codes` to `[K,R]` with `subgroupShuffle` across 4-lane quads, and compiling pipelines in parallel should raise matmul throughput ~15% without increasing load time. Kept (`34d56a7`): `+14.6%` / `+17.0%` (run 1) and `+9.4%` / `+14.1%` (run 2, `loadMs 849 -> 857 ms`), all checks PASS.

**19.** Fusing `ffn_gate`, `ffn_up`, and `SwiGLU` into one Q4 prefill dispatch shares activation loads across both projections and eliminates 48 dispatches plus intermediate `B_GATE`/`B_UP` writes per batch. Kept (`9218c4f`): `+3.8%` at 128 and `+4.4%` at 512 across 7 rounds (`loadMs 887 -> 861 ms`, `gpuBytes` unchanged), all checks PASS.

**20.** Reducing SwiGLU accumulators (`wg(8,16)` `4R x 2T`), cutting attention shuffles (`wg(8,8)` 2Q/row), raising `prefillBatchSize` to 256 with pipelining (shrinking unused `B_GATE`/`B_UP` to 1 row), and skipping superseded non-f16 shaders should cut both compute and outside-GPU overhead. Reverted (`tries/20.patch`): `+1.3%` at 128 (within noise) and `-0.5%` at 512 (`loadMs 901 -> 1244 ms`). Diagnostic profiling showed `batch=256` + pipelining cut outside-GPU time (`15.01 -> 4.51 ms`) and `attention wg(8,8)` cut attention (`16.25 -> 14.48 ms`), but `wg(8,16)` SwiGLU regressed `+16.9 ms` (`146.60 -> 163.51 ms`) across 24 cold-weight layers at `T=256`.

### Round 3 profiling & microbenchmark screens (not counted as tries)

- **Baseline profile (`0f4abce`, 2026-12-27 13:44 UTC, `lowpowermode 1`)**: p512 GPU `470.81 ms` (`0.778 TFLOP/s` whole-GPU, `0.838 TFLOP/s` matmul), outside-GPU `7.60 ms`; `matmul_q4_prefill_f16` `437.32 ms`, `attention_64` `91.62 ms`, `swiglu` `7.21 ms`, `rmsnorm` `2.16 ms`, `rope_cache` `1.18 ms`.
- **Post-Try-19 profile (`9218c4f`, 2026-12-27 15:12 UTC, load `1.74`, `lowpowermode 1`)**: p128 TTFT `76.23 ms` (`1679 tok/s`), GPU `75.30 ms`, outside-GPU `1.56 ms` (`swiglu_f16_subg` `36.96 ms`, `matmul_f16_subg` `34.21 ms`, `attn_prefill_subg` `1.44 ms`, `decode_subg` `1.38 ms`, `rmsnorm` `0.66 ms`, `rope` `0.33 ms`). p512 TTFT `311.62 ms` (`1643 tok/s`), GPU `300.88 ms` (`1.218 TFLOP/s` whole-GPU), outside-GPU `15.01 ms` (`swiglu` `146.60 ms`, `matmul` `133.37 ms`, `attn` `16.25 ms`, `rmsnorm` `2.36 ms`, `decode` `1.38 ms`, `rope` `0.92 ms`).
- **Tint MSL inspection**: dumped compiled Metal for `matmul_q4_prefill_f16` — Tint already proves `codes[]` and `activations[]` indexes in bounds and emits zero workgroup bounds clamps.
- **Matmul screens**: `32x64 wg(8,16)` `[K,R]` with `subgroupShuffle` reached `~1.5–1.6 TFLOP/s` exact FP32; rejected `vec4<f32>` pre-scaled codes (`-25%` to `-35%`, doubles TG read bytes), pre-scaled `vec4<f16>` codes (`+4%` on SwiGLU but `~5e-4` relative error fails unit tolerance), `subgroupShuffle(vec4<f32>)` zero-TG broadcast (`2.5x–20x` slower due to scalarized shuffles and spilling), `4R x 8T` (`0.75x`), `8R x 4T` (`0.80x`), `8R x 8T` (`0.47x`), `64x32 wg(16,8)` (`0.91x`), `32x64 wg(8,32)` (`0.83x`), double-buffered SwiGLU (`0.82x`), and QKV fusion (needs 9–14 storage buffers vs WebGPU's 8-buffer limit).
- **Attention screens**: `wg(8,8)` 2Q/row `KV_TILE=16` won `+6%` to `+10%` (`diff=0`); `KV_TILE=32` (`0.74–0.92x`) and `wg(4,16)` 1Q/row (`0.40–0.57x`) regressed.
- **Engine batch screens**: `batch=256` with pipelining beat `batch=128` by `+4.0%` at p512 (`313.8 -> 301.8 ms`); `batch=512` regressed to `342.9 ms` (`0.915x`) from L2 thrashing.

