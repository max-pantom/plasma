# Pulse mixed weights
Node CPU profile of eight original layouts concentrated in WASM function 180.
Both new local files fail in the reader on Q5_0 before GPU dispatch.
Try 1 hypothesis — retain compressed blocks and dispatch by descriptor type through
the entire pipeline, keeping old Q4_0/Q8_0 paths unchanged.

| # | idea | polish or rethink | before → after | equivalence | kept |
|---|---|---|---|---|---|
| 1 | Dispatch inline GGML blocks by tensor format | rethink | 2/8 → 4/8 headers, 2/3 generation | FAIL, default tying diverged at step 28 | no |

## Stopped on the reference check

Default tying of the separate file failed at zero-based step 28 of development
case 7 (zero-based). The 34 prompt tokens plus 28 reference tokens give a
62-token prefix. Raw logits on the same history follow.

| Evaluator | Token 25 | Token 198 | Winner |
|---|---:|---:|---:|
| llama.cpp on GGML-expanded F32, F32 KV | 20.70384 | 20.77063 | 198 |
| Pulse WebGPU fresh logits | 20.757217 | 20.752287 | 25 |
| Independent NumPy F32 forward pass | 20.757250 | 20.752249 | 25 |

The independent check used the same GGML dequantizers and a separate NumPy
implementation of all 24 layers, causal attention with 14 query and 2 KV heads,
split-half RoPE, RMSNorm, SwiGLU and the Q5_0 embedding as output. No sampling.
Both Pulse and NumPy disagree with the locked reference by 0.06679 in its
greedy regret metric, above 0.05. This checks the failing prefix only.
No tolerance or expected result changed. The implementation was removed per
the wish rules. A human must resolve the reference conflict before another attempt.

### Attempt results before rollback
- Published headers accepted 4/8. No published Q4_K_M weights loaded.
- Separate output passed 13/13 dev and 7/7 held-out, zero near-ties, max 0.05481,
  RMSE 0.01972 or less, Pearson at least 0.999982.
- Native tied passed 13/13 dev and 7/7 held-out, one near-tie, max 0.04306,
  RMSE 0.01420 or less, Pearson at least 0.999991.
- Default tying stopped at the mismatch above. Overall proof FAIL.
- 40 legacy greedy and seeded outputs including stream chunks matched exactly.
  Paired candidate/original time ratios over 33 pairs were 0.991 fresh,
  0.976 decode per token, 0.983 repeat. Individual timings were noisy.
- Synthetic GGML comparison passed 12/12 across 3 formats and 4 operations.
  Typecheck passed, npm tests 9/9, Blood Pulse 14/14, Pulse text 18/18,
  Cell 23/23 including eight cached. Pulse integration passed both output modes.
  Step 2 passed 13/13 dev, 7/7 held-out, logits 7/7, behaviour 3/3, one near-tie.
- Unchanged bench/pulse-kv/run.sh --final failed identically on original and
  candidate. Both had 21/21 cases, 7/7 held-out, 9/17 features and three
  violations. Its exclusions miss pulse-chunk weight URLs when inventorying
  and corrupting stored KV. No benchmark edits.
- Source A.gguf was read-only. No model downloads. Scratch peaked below 3 GB.

## Code put back on benchmark-not-ready
The owner asked for try 1 to live on `benchmark-not-ready`. This is not a hit: the locked proof still
fails on this branch, because its llama.cpp answer key disagrees at the step above. A replacement key
has been written and awaits the owner's approval. Do not merge to `main` before the locked proof passes.
