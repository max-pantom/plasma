# Pulse decode and attention, speed round 2

The measurements below are historical and used the separate Q8_0 output head. Pulse now defaults to the tied Q4_0 embedding for output. Current Q4 prefill has optional f16 kernel variants.

Pulse now decodes at 1.74× WebLLM after a 512-token prompt (122.8 against 70.4 tok/s) and 1.64× after 128. Both rungs of the wish, 1.2× and 1.5×, are met. Prefill and time to first token still miss the step 2 targets; they belong to the prefill wish.

Locked benchmark: engine commit `0782706`, five timed rounds after warm-up, alternating with WebLLM 0.2.89 in one Chromium 158.0.8127.18 session on an Apple M4 (16 GB, macOS 27.0.1). One-minute load average 2.0 at the start and 1.3 at the end. Another builder shares this machine; the heavy lock kept GPU jobs apart.

## Final scoreboard

Medians, with min–max for Plasma. Throughput in tok/s, latency in ms. "Before" is the locked benchmark that opened this wish (load about 2.3).

| Metric | Before | Plasma now | WebLLM | Ratio now |
|---|---:|---:|---:|---:|
| Decode, 512 | 71.1 | 122.8 (121.5–124.1) | 70.4 | 1.74× |
| Decode, 128 | 96.3 | 132.8 (130.3–136.4) | 81.2 | 1.64× |
| Decode, code prompt | — | 132.6 | 81.0 | 1.64× |
| Decode, French prompt | — | 144.7 | 81.6 | 1.77× |
| Prefill, 512 | 569.8 | 699 | 1591 | 0.44× |
| Prefill, 128 | 635.0 | 647 | 1426 | 0.45× |
| TTFT, 512 | 898.6 | 732 | 322 | 2.27× |
| TTFT, 128 | 201.6 | 198 | 90 | 2.21× |
| Cold load | 1716 | 1739 | 1137 | 1.53× |
| Peak footprint, MB | 856.0 | 840.2 | 1258.4 | 0.67× |
| Engine gzip, MB | 0.280 | 0.3 | 3.1 | |

Cold load varied from 1715 to 1804 ms across the runs in this session; three interleaved cold pairs after the attention change measured 1773 against 1774 ms.

## What changed

Profile: [step-2-decode-profile.md](step-2-decode-profile.md).

1. **Attention without per-tile barriers** (`vein/kernels/attention_64.wgsl`). The old kernel stopped about six times for every 16 cached positions. In the new one each of 64 lanes walks its own positions with a private online softmax, and the 64 partial results are added once at the end in a fixed tree (14 barriers per head, however long the cache). Plasma uses it when the head size is 64, for prefill and decode. Other head sizes keep the old kernel. It needs no subgroups and no f16.
2. **The next greedy step is queued early.** The chosen token is copied to the input buffer on the GPU, and the next step is submitted before the current token is read back, so the GPU no longer idles during readback. After a stop token or abort, at most one queued step is thrown away and `generate()` waits for it. Sampling is unchanged, one step at a time, because the CPU picks the token. A request can run one decode step more than it needs; its KV entries are past the end and are overwritten.

The KV cache layout and format (f32, position first) are unchanged, and so is the contract.

## Long contexts

Median of five interleaved rounds, the starting engine against try 1 (attention only), then try 1 against try 3 (with the queued step), 32 generated tokens:

| Cache length | 128 | 512 | 2000 | 4000 |
|---|---|---|---|---|
| Decode, try 1 | 97.2 → 118.0 | 71.5 → 110.6 | 35.2 → 96.8 | 20.1 → 79.1 |
| Decode, try 3 | 106.0 → 123.8 | 104.2 → 118.9 | 97.4 → 101.7 | 79.0 → 82.9 |
| Prefill, try 1 | 634 → 703 | 590 → 695 | 345 → 561 | 214 → 432 |

## Tries

| Try | Decision | Decode 512 | Note |
|---|---|---:|---|
| 1. Barrier-free attention | Kept | 71.5 → 110.6 | |
| 2. `unpack4x8unorm` in the Q4 decode matmul | Reverted | 107.2 → 107.9 | Within noise |
| 3. Queue the next greedy step | Kept | 104.2 → 118.9 | |

Per-try numbers come from a temporary A/B harness that alternates two frozen builds in one browser; the scoreboard above comes from the locked benchmark. [Try log](../.wish/pulse-attention/log.md) · [Structured runs](../.wish/pulse-attention/runs.json) · [Visual report](../.wish/pulse-attention/report.html)

## Verification

- Locked proof with subgroups on and off: `correctness=PASS dev=13/13 heldout=7/7 logits=7/7 behaviour=3/3 near_ties=0/8`. That decode trial predates the current f16 prefill variants.
- Full-vocabulary logits of the old and new attention kernels at lengths 63, 64, 65, 2000 and 4096 (the context limit), prefill and decode, subgroups on and off: largest difference 5.1e-5, same top token everywhere.
- Vein unit tests include `attention_64` against a float64 reference, at positions up to 32767.
- Pulse unit tests, with the 128 MiB binding split and subgroups on and off, include a new check that replays queued decode steps against fresh prefills, aborts mid-run and throws from `onToken`.

## Where the time goes now

At 512 tokens a step is about 6 ms of GPU work. The Q4 layer projections take about 4.5 of it and the Q8 output head about 1.4; attention is about 1. The output head already reads weights at about 100 GB/s, close to what this memory gives. Unpacking is not what limits the Q4 kernel (try 2); reading fewer bytes (f16 or packed activations, fewer re-reads of activations) is the next thing to look at. Attention still grows with the cache and passes the matmul at a few thousand tokens. An f16 cache was not tried.
