# Pulse prefill profile before tuning

Baseline `c1f5f37`, Apple M4 with 10 GPU cores, Chromium 158 on the physical Metal adapter. The probe used the public 128- and 512-token benchmark messages, the stock 32-token batch and the first greedy token. Five warm trials per length and instrumentation mode were interleaved. The probe served temporary JS instrumentation over loopback. The engine, weights and locked proof on disk were untouched. All modes returned the same first token for each prompt. The machine load was about 3.

| Median (ms) | 128 | 512 |
|---|---:|---:|
| TTFT without GPU timestamps (min–max) | 507.83 (478.89–511.67) | 2261.87 (2070.26–2350.90) |
| TTFT with one timestamp pair per batch | 497.10 | 2123.33 |
| TTFT with one timestamp pair per dispatch | 501.34 | 2160.42 |
| GPU span, whole batch pairs summed | 478.22 | 2091.78 |
| Queue wait plus final mapping, whole batch pairs | 495.92 | 2119.35 |
| Wait less GPU span, paired per request | 6.49 | 29.00 |
| Extra profiler map after completion | 0.48 | 1.79 |
| Blood command patch | 0.015 | 0.065 |
| Copy prompt IDs to WASM | 0.005 | 0.045 |
| Upload prompt IDs | 0.035 | 0.110 |
| Encode commands and stage uniforms | 0.490 | 1.995 |
| Finish encoder and submit | 0.045 | 0.150 |
| Chat template and tokenizer | 0.105 | 0.160 |
| CPU first-token selection, decode and append | 0.010 | 0.010 |

Wait less GPU span includes scheduling, input writes, GPU copies, work-done delivery and final token mapping. It does not isolate CPU idle from GPU housekeeping. Individual medians need not add up. One 128-token whole-batch trial had 347 ms of residual queue wait over four batches. The warm split and whole-batch TTFT medians are within 2% of each other at both lengths. The first 128-token request after load took 493.33 ms. That single load does not establish cold shader-cache behavior, but first use did not dominate this trace.

## Batch timeline

The entries below are median GPU span / queue wait, in ms. The last batch includes one final norm, vocabulary projection, GPU selection and mapped token read.

| Batch (32 tokens) | 128 | 512 |
|---:|---:|---:|
| 1 | 109.38 / 112.98 | 120.13 / 122.02 |
| 2 | 118.69 / 120.04 | 123.14 / 124.79 |
| 3 | 120.72 / 122.22 | 126.75 / 128.32 |
| 4 | 124.98 / 126.29 | 123.73 / 125.12 |
| 5 | — | 126.88 / 128.11 |
| 6 | — | 123.54 / 124.99 |
| 7 | — | 128.06 / 129.32 |
| 8 | — | 128.25 / 129.65 |
| 9 | — | 129.96 / 131.25 |
| 10 | — | 134.55 / 135.86 |
| 11 | — | 135.20 / 136.57 |
| 12 | — | 139.13 / 140.59 |
| 13 | — | 137.36 / 138.95 |
| 14 | — | 140.05 / 141.77 |
| 15 | — | 138.22 / 139.72 |
| 16 | — | 143.72 / 148.28 |

## Kernel attribution

These are sums of timestamp-pair durations from a separate one-dispatch-per-pass replay of the same lists. Timestamp steps were about 65.5 µs. Metal pass intervals can overlap or include pass overhead, and the sums exceed the whole-pass timeline. Treat short kernels with zero ticks as below resolution and use the sums for ranking and approximate per-kernel throughput.

| Kernel | 128 summed ms | 512 summed ms |
|---|---:|---:|
| Q4 embedding | 0.07 | 0.07 |
| Q4 prefill matmul | 613.09 | 2444.95 |
| RMS norm | 2.10 | 7.73 |
| RoPE and KV write | 0.66 | 3.15 |
| Causal attention | 14.68 | 239.80 |
| SwiGLU | 2.10 | 8.26 |
| Q8 output matmul, subgroup | 1.84 | 1.70 |
| Select tiles | <0.07 | <0.07 |
| Merge selection | <0.07 | <0.07 |

Layer projections account for about 97% and 90% of the attributed sums. Using `2 × width × rows × tokens` for useful dense operations gives 91.60 and 366.41 GFLOP of layer projections, or 149.4 and 149.9 GFLOP/s. Whole-request GPU spans put a ceiling of 192 and 175 GFLOP/s on their effective end-to-end contribution. The Q8 head does 0.272 GFLOP once, at about 148 and 160 GFLOP/s by per-pass timestamps. The layer rate is roughly 3.5% of an estimated 4.3 TFLOP/s M4 FP32 peak. That peak is a hardware arithmetic estimate and does not include unpacking, memory traffic or workgroup synchronization. [M4 GPU specifications](https://www.cpu-monkey.com/en/igpu-apple_m4_10_core)

The first try should reuse each dequantized Q4 tile across more than four tokens and share input loads across output rows. Attention grows with prefix length and is the next substantial cost. Queue and CPU overhead together offer only a few percent at the existing batch size. The output projection already runs for just the last token.
