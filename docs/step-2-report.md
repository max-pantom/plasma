# Step 2 report: Pulse and Vein

Pulse runs Qwen2.5-0.5B-Instruct (4-bit) in the browser on WebGPU. It is finished, with three targets missed. Max accepted the prefill miss on 2026-12-27.

## Scoreboard

Commit `58c9823`, 2026-12-27, Apple M4, Chromium 158, two runs of `bench/step2/run.sh --tools plasma,webllm`, five alternating rounds each. **Provisional:** Low Power Mode was on and the machine was shared. Ratios are Pulse divided by WebLLM 0.2.89, median per run.

| Measure | Run 1 | Run 2 | Goal | Result |
|---|---:|---:|---:|---|
| Decode, 128 tokens | 139.5 / 76.7 tok/s, 1.82x | 135.9 / 81.0, 1.68x | ≥ 1.2x | met |
| Decode, 512 tokens | 128.1 / 67.7 tok/s, 1.89x | 129.3 / 69.6, 1.86x | ≥ 1.2x | met |
| Prefill, 128 tokens | 1376 / 1586 tok/s, 0.87x | 1539 / 1608, 0.96x | ≥ 1.2x | **missed** |
| Prefill, 512 tokens | 1529 / 1579 tok/s, 0.97x | 1587 / 1557, 1.02x | ≥ 1.2x | **missed** |
| Time to first token, 128 | 93 / 81 ms, 1.15x | 83 / 80 ms, 1.05x | ≤ 0.8x | **missed** |
| Peak memory | 725 / 1258 MB, 0.58x | 723 / 1257 MB, 0.58x | ≤ 0.8x | met |
| Engine, gzip | 0.30 / 3.05 MB | same | ≤ 1 MB | met |
| Weights downloaded | 284.2 / 278.0 MB | same | no larger | **missed by 2%** |
| Load to ready | 1.53 / 1.80 s | 1.53 / 1.86 s | none | |
| Raw load | 1.44 / 1.17 s | 1.44 / 1.17 s | none | slower |

When each engine runs alone instead of alternating, WebLLM's prefill lead is larger: Pulse is at 0.82x and 0.89x for 128 tokens, 0.76x and 0.90x for 512. Decode alone is 1.74x and 1.83-1.85x.

Raw data: [run 1](step-2-results/run1.json), [run 2](step-2-results/run2.json).

**Why prefill missed.** About 94% of its GPU time is 4-bit matrix multiplication with f32 activations. WebLLM uses f16 activations. In a microbenchmark f16 activations were 7 to 20% faster but failed Pulse's unit tolerance. The standard WebGPU subgroup-matrix feature could give more; it is still experimental in Chromium.

**Why the weights missed.** Pulse downloads the unmodified GGUF by HTTP Range, including about 6 MB of header it does not use.

## Correctness

- Locked proof: 13/13 development prompts, 7/7 held-out, 7/7 logits, 3/3 behaviour, one near-tie of the eight allowed (`chat-basic`, step 17, regret 0.00042).
- The reference is llama.cpp on the same tied weights. It was re-locked once, in `1c3891d`, when Max approved the smaller tied model. Tolerances, prompts and checks did not change.
- Every Vein kernel matches a CPU calculation; Pulse passes with f16 off, subgroups on, and weights split across bindings.
- The tied model predicts text slightly worse than the 8-bit output layer (perplexity 1.9 to 6.1% higher): [quality](step-2-quality.md).
- Cell is unchanged and its locked tests all pass: 1.2 million differential comparisons in the suite, 8,916 WASM comparisons, 0 mismatches.

## Spikes

- **2a, Blood driving WebGPU:** yes. 1,000 dispatches took 62.1 ms with one submission each and 2.1 ms as one recorded list. Pulse therefore records command lists in Blood, and Capillary replays them. [Details](spike-2a.md).
- **2b, native GPU path:** optional, not done.

## Speed rounds

| Round | Start | End |
|---|---|---|
| Prefill, 128 tokens (20 tries, all used) | 231 tok/s | about 1,380 to 1,540 |
| Decode, 512 tokens (attention) | 71.5 tok/s | 119 |
| Tied output layer | 429 MB download | 284 MB; decode 4 to 6% faster |

Details: [prefill](step-2-prefill.md), [decode](step-2-decode.md), [tied model](step-2-tied-model.md).

## Review

Opus 5.5 reviewed the branch in two parts. Both must-fix findings are fixed:

1. The prefill attention subgroup kernel gave wrong results on GPUs with subgroups under 16. It now runs only where the adapter reports at least 16.
2. The load-time check used 6 tokens and never reached the code used by longer prompts. It now uses 81. This is the likely cause of about 0.08 s more load time than before the fixes.

Also fixed: one failing subgroup kernel no longer disables the others; changed model files are detected in the background; the demo recovers when a chat passes the context limit; sampling with the demo's settings takes about 0.15 ms per token instead of 31 ms; oversized model metadata is rejected; tests that could pass without checking now fail.

Not fixed: the subgroup matmul kernels assume lanes are numbered in order, which WGSL does not promise. The load-time check covers it and falls back.

## Not tested

- Safari (needs a check by hand).
- Any GPU other than the Apple M4. Small-subgroup behaviour was only simulated.

## Model

`qwen2.5-0.5b-instruct-q4_0.gguf` from [Qwen/Qwen2.5-0.5B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67), Apache-2.0, SHA-256 `7671c0c304e6ce5a7fc577bcb12aba01e2c155cc2efd29b2213c95b18edaf6ed`. The demo is not deployed.
