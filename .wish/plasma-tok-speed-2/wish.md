# Wish: plasma-tok-speed-2 (speed round 2, fair benchmark)

Goal: on the fair benchmark, Plasma beats the best rival on every vocabulary: one core and all cores >= 1.5x, latency p50/p99 <= 0.67x, WASM >= 0.8x native and >= 2x JS rivals, memory <= 0.8x, load <= 0.67x, 0 allocations per call, WASM gzip <= 300 KB. First milestone: match HF (1.0x) on one core. Vocabularies: GPT-2 (json and tiktoken), cl100k, o200k, Llama 3, Qwen 2.5.
Proof: `bench/harness.py` + `tests/locked/*` at lock commit `039c397990c3a5e03b5c07bcc99ba64f3ef7b92e` (the fair benchmark, approved by Max; see `lock-sha`). Round 1 (`.wish/plasma-tok-speed`, lock 5bae2a8) is left as it was. Skill version 0.3.0.
Accepted by Max in advance (list of six wishes + extras); no further Accept was waited for.
Branch: `step-1-tokenizer`. Allowed: any change outside bench/ and tests/locked/ (plasma-tok/, plasma-tok-wasm/, scripts/, demo/, README, docs). Off-limits: bench/ and tests/locked/ existing files; never write `wish-lock: approved`.
New files under bench/results/ (report-fair.md/json) are added at the very end; existing ones are not touched.

## Baseline: fair run, data/bench-runs/fix0-full (MB/s; Plasma vs best rival, HF tokenizers 1.0.1 engine-only)
| vocab | 1 core Plasma | best rival | all cores Plasma | best rival |
|---|---|---|---|---|
| gpt2-json | 72.6 | 227.0 | 440 | 1742 |
| gpt2-tt | 91.4 | 226.4 | 633 | 1808 |
| cl100k | 93.4 | 214.8 | 543 | 1435 |
| o200k | 69.0 | 165.7 | 484 | 1042 |
| llama3 | 81.5 | 184.8 | 539 | 1315 |
| qwen2.5 | 60.3 | 147.1 | 432 | 1004 |

Latency p50 1.55-2.07x HF; WASM 0.30-0.45x native; gpt2-json load 0.69x; Qwen 0.005 allocations per call.

Ladder (per vocab, one core): 1.0x HF (milestone) -> 1.5x HF (target).

## Wishes (in order)
1 short-prompt overhead; 2 hand-written Unicode pre-tokenizer; 3 bounded exact word cache; 4 better merging; 5 SIMD ASCII fast path; 6 WASM; then profile-driven ideas; plus a cap on --threads.

## Measurement notes
Machine is shared (load about 4-5). Before/after timings interleave the two binaries. Nothing runs alongside a timing run.
