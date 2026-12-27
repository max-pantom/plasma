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

## Wishes (in order; accepted by Max, list replaces the earlier one)
Goal: beat Hugging Face's engine with a different design, not by polishing the same one.
Targets: one core and all cores >= 1.5x the best rival (first milestone 1.0x); latency p50 and p99 <= 0.67x; WASM >= 0.8x native and >= 2x JS rivals; memory <= 0.8x; load <= 0.67x; 0 allocations per call; WASM gzip <= 300 KB.
Step A (done first, no tokenizer changes): profile + explain -> `bench/results/profile.md` (committed once; it is locked after commit).
Step B, each its own wish:
1. Whole-word table: top 100k-500k pre-tokenized pieces of a separate open corpus (no WikiText, no English Wikipedia, no benchmark/test data), exact IDs precomputed through the merge path, collision-free perfect hash, full-byte compare on hit, test of every entry against the merge path; hit rate on the benchmark and on held-out text; size per vocabulary.
2. Vocabulary compiled at build time (perfect-hash tables + flat arrays), runtime-loaded path kept; compiled tables chosen only on a strong content hash of the whole file (counted in load time); WASM may load tables as a separate file.
3. SIMD pre-tokenizer per pattern family (NEON; WASM SIMD128), differential-tested against the regex; regex stays as fallback. cl100k and o200k patterns differ (A1), so they are separate families.
4. Linear-time backtracking BPE for table misses (Blood implementation), verified identical per vocabulary.
5. Short-prompt path and threading: buffers built once, no pool under about 64 KB, fix the A3 findings (static ranges, serial concat), 0.005 allocations per call on qwen, cap on --threads.
6. WASM pass: SIMD128 confirmed, tables in linear memory, typed-array view out, no per-call string conversion, validity documented; re-measure.
Then profile-driven ideas only. Not this round: GPU batch tokenizing once Vein exists.
Per wish: lock check, build, locked goldens + differential subset, before/after interleaved, log idea/before/after/equivalence/keep. Kept wish: full tests/locked/run.sh, tests/unit, `blood check`, `blood lint`, `blood test`; all six vocabularies byte-identical.
Allowed new lock-dir files: bench/results/profile.md, report-fair.md, report-fair.json only (scripts/try.sh ignores pure additions, fails on modify/delete/rename).

## Measurement notes
Machine is shared (load about 4-5). Before/after timings interleave the two binaries. Nothing runs alongside a timing run.
