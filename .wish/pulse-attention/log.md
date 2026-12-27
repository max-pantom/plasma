# | idea | polish or rethink | before -> after | equivalence | kept
|---|---|---|---|---|---|
| 1 | Barrier-free attention: each lane runs its own online softmax, then a fixed tree merge | rethink | 71.5 → 110.6 tok/s | PASS | kept |
| 2 | Unpack Q4 nibbles with unpack4x8unorm in the decode matmuls | polish | 107.2 → 107.9 tok/s | PASS | reverted |
| 3 | Queue the next greedy step on the GPU before the current token is read back | rethink | 104.2 → 118.9 tok/s | PASS | kept |

**Try 1.** Attention should stop growing with the cache once the six barriers per 16 positions are gone. Decode 128: 97.2 → 118.0, 512: 71.5 → 110.6, 2000: 35.2 → 96.8, 4000: 20.1 → 79.1 tok/s. Prefill 128: 634 → 703, 512: 590 → 695 tok/s; TTFT 202 → 182 and 868 → 737 ms. Peak 923 → 840 MB, load 1773 → 1774 ms (3 cold pairs). Output ids identical in all four workloads. Locked proof, Vein (with new attention_64 cases) and all four Pulse variants passed. Head sizes other than 64 keep the old kernel.

**Try 2.** The decode Q4 matmul is the largest cost, so cheaper unpacking should speed it up. Decode 128: 111.3 → 114.8, 512: 107.2 → 107.9 tok/s (5 interleaved rounds, ranges overlap). Within noise: unpacking is not what limits this kernel.

**Try 3.** About 2.5 ms of each 8.7 ms step was submit-to-mapped wait with the GPU idle. The greedy token is now copied to the input buffer on the GPU and the next step is queued before the readback resolves; sampling is unchanged. 5 rounds: decode 128: 106.0 → 123.8, 512: 104.2 → 118.9, 2000: 97.4 → 101.7, 4000: 79.0 → 82.9 tok/s. A 12-round recheck under rising load: 128: 107.0 → 119.9, 512: 106.8 → 115.7. TTFT 128: 182 → 209 ms in the first run and 193 → 203 ms in the recheck, ranges overlapping; the change does nothing before the first token. Output ids identical. Locked proof (subgroups on and off) and all four Pulse variants passed, with a new test that replays queued steps against fresh prefills and aborts mid-run.
