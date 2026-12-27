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
