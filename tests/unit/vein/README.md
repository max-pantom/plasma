# Standalone Vein kernel tests

Run `tests/unit/vein/run.sh` from the repo root. The Node 22 runner drives
cached Chromium through CDP and uses the real Apple adapter. It imports no
Capillary code and installs no packages. `VEIN_GGUF` and `VEIN_CHROMIUM`
override the defaults. Use `tests/unit/vein/run.sh --timing` for the timing
suite, which takes the shared machine lock.

The test file is Qwen2.5-0.5B-Instruct Q4_0, Apache-2.0, SHA-256
`7671c0c304e6ce5a7fc577bcb12aba01e2c155cc2efd29b2213c95b18edaf6ed`.
[Qwen GGUF file](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/blob/main/qwen2.5-0.5b-instruct-q4_0.gguf)

## Correctness on Apple M4

The current manifest includes the original embedding, matmul, normalization,
RoPE/cache, attention, elementwise and selection kernels. It also includes
64-wide decode and prefill attention, Q4 prefill matmul and fused SwiGLU
variants, and subgroup variants for supported matmul, prefill attention and
fused SwiGLU kernels. The Q4 prefill f16 variants are 17, 19, 22 and 23.

In the original run, 80 cases passed across 14 baseline pipelines and two subgroup variants.
The oracle reads quantized GGUF bytes directly and uses JavaScript float64
calculations. The device sees separately packed scales and quants. Random
blocks include zero, subnormal and negative binary16 scales. Cases include
odd dimensions and partial blocks, the full FFN projection shapes, real
weight blocks for both formats and multiple cache positions through 32767.
The attention oracle materializes scores and normalizes them in separate
passes. Top-k cases exercise tile boundaries, ties and short final tiles.

The error rule is `absolute_error <= atol + rtol * abs(cpu)`.

| Kernels | Cases | atol | rtol | Largest absolute error |
| --- | ---: | ---: | ---: | ---: |
| Q4/Q8 embedding | 10 | 0 | 0 | 0 |
| Q4/Q8 matmul decode and prefill, including subgroup decode | 30 | 5e-4 | 2e-5 | 1.73e-5 |
| RMSNorm, bias add, SwiGLU, residual add | 16 | 3e-6 | 3e-6 | 7.24e-7 |
| RoPE and KV writes | 7 | 5e-5 through position 1023, then 2e-7 × starting position | 6e-5 | 1.26e-3 at position 32767 |
| Grouped causal attention | 7 | 3e-5 | 3e-5 | 1.27e-7 |
| Greedy and top-k tile selection and merge | 10 | 0 | 0 | 0 |

Copied V values and all untouched cache positions are expected to match
their originals. RoPE's angle rounding grows with position when compared
with the float64 reference. The f16 Q4 prefill kernel keeps only integer weight codes in f16 and passes the
same rule (largest error 2.0e-6). A trial using f16 dot products in Q4 prefill
exceeded the pre-set tolerance (0.00507 absolute error at a limit of
0.00429), so activations and sums stay f32.

## Provisional timing

Apple M4, macOS 27.0.1 (26A434), headless Chromium 158.0.8127.18,
adapter vendor `apple`, architecture `metal-3`, fallback false.
Each median uses five samples after a warm-up. Individual GPU samples
average twelve copies of the dispatch in a timestamped pass. The
per-kernel table is from the first completed timing run and includes
cached data effects. Both full-graph runs are shown to expose variation
on the shared machine.

| Workload | Median GPU time |
| --- | ---: |
| Embedding Q4 / Q8, width 896, 3 IDs | 2.2 / 1.2 µs |
| Matmul Q4 decode, 896 → 4864 | 83.9 µs baseline, 63.0 µs subgroups |
| Matmul Q4 decode, 4864 → 896 | 50.9 µs baseline, 44.7 µs subgroups |
| Matmul Q4 prefill, 7 tokens, 896 → 4864 / 4864 → 896 | 400.2 / 371.2 µs |
| Matmul Q8 decode, 896 → 137 real rows | 4.2 µs baseline, 3.2 µs subgroups |
| Matmul Q8 prefill, 7 tokens, 896 → 137 real rows | 22.8 µs |
| RMSNorm, 5 × 896 | 6.7 µs |
| Bias add / SwiGLU / residual add, 5 × 896 | 2.4 / 2.0 / 2.0 µs |
| RoPE and cache append, decode position 127 / 17-token prefill | 2.1 / 3.9 µs |
| Attention, decode position 127 / 17-token prefill | 79.0 / 19.5 µs |
| Attention, decode positions 1023 / 32767 | 338.8 µs / 15.26 ms |
| Greedy tiles / merge, full vocabulary | 6.2 / 2.5 µs |
| Top-8 tiles / merge, full vocabulary | 45.2 / 21.3 µs |

| Full decode replay, 294 dispatches at position 127 | GPU median [min–max] | Wall median [min–max] | Estimated tokens/s from wall median |
| --- | ---: | ---: | ---: |
| Baseline, run 1 | 9.38 [8.56–12.87] ms | 11.50 [10.20–18.50] ms | 87 |
| Subgroup decode matmuls, run 1 | 6.83 [6.27–7.21] ms | 9.30 [8.50–9.90] ms | 108 |
| Baseline, run 2 | 13.55 [13.38–13.81] ms | 16.10 [15.80–16.70] ms | 62 |
| Subgroup decode matmuls, run 2 | 11.75 [11.54–12.10] ms | 15.10 [14.70–16.10] ms | 66 |

The replay uses resident real weights, prebuilt bind groups, a fixed input
token, zero-initialized history, and a four-byte token readback. Both
paths returned token 277 in the smoke test. The CPU checks establish
per-kernel correctness. End-to-end greedy parity, prefill throughput,
Blood/WASM overhead, and comparison with WebLLM need the integrated
engine and rival harness. Attention is the long-context bottleneck in
these measurements.
