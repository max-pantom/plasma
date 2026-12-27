| # | idea | polish or rethink | before -> after | equivalence | kept |
|---|---|---|---|---|---|---|
| 1 | Share f32 Q4 tiles across 16 tokens | rethink | 230.8 → 443.2 tok/s | PASS | kept |
| 2 | Two f32 token accumulators per lane | polish | 429.4 → 639.8 tok/s | PASS | kept |
| 3 | Widen the prefill attention softmax tile to 32 positions | rethink | 622.8 → 525.1 tok/s | PASS | reverted |

**Try 1.** Sharing both operands should cut redundant reads and unpacking enough to materially raise throughput. TTFT fell 554.7 → 288.8 ms at 128 and 2264.0 → 1253.9 ms at 512. Prefill at 512 rose 226.2 → 408.3 tok/s. Decode rose 94.1 → 97.3 tok/s at 128 and 70.3 → 71.1 tok/s at 512. Peak footprint fell 897.6 → 858.8 MB and load fell 1881.6 → 1844.5 ms. Prefill rose 92% at 128 and 81% at 512, with overlapping decode and cold load ranges and lower sampled peak footprint. Locked proof passed both modes and Vein and Pulse passed.

**Try 2.** Reusing each weight vector for two outputs should reduce shared-memory reads and raise throughput on full tiles. 128 tokens, prefill 429.4 → 639.8 tok/s, TTFT 298.1 → 200.1 ms, decode 98.5 → 98.4 tok/s. 512 tokens, prefill 417.6 → 605.8 tok/s, TTFT 1226.0 → 845.2 ms, decode 72.9 → 72.8 tok/s. Peak 907.8 → 974.2 MB, load 2009.1 → 2283.7 ms. Every speed pair improved prefill at both lengths. The five-pair guard recheck measured cold load 1920.2 → 1868.2 ms and median paired peak difference +4.8 MB with 39.6 MB median absolute deviation. Peak observations spanned 875.4–967.6 MB before and 851.7–953.0 MB after. This puts the apparent cold-load and footprint regressions from the first comparison within observed variation.

**Try 3.** A larger key tile and parallel exponentiation should reduce barrier overhead, especially at 512 tokens. 128 tokens, prefill 622.8 → 525.1 tok/s, TTFT 205.5 → 243.8 ms, decode 90.3 → 89.4 tok/s. 512 tokens, prefill 557.0 → 577.6 tok/s, TTFT 919.3 → 886.4 ms, decode 67.7 → 70.0 tok/s. Peak 895.7 → 967.1 MB, load 1821.0 → 1748.6 ms. The 512-token median gained 4%, with one paired loss and wide spread. The 128-token median fell 16%. This did not meet the speed gates despite passing equivalence.
