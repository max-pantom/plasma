# Q4_K_M against Q4_0

2027-01-01T17:13:07.507Z. Qwen2.5 0.5B, Pulse defaults, 9 paired rounds per prompt length, medians.
apple metal-3, Chromium 158.0.8127.18. Low Power Mode before/after: ON/ON.
The Q4_K_M file was made on this computer with llama-quantize.

| Measure | Q4_0 | Q4_K_M | Q4_K_M / Q4_0 | 95% range |
|---|---:|---:|---:|---:|
| Load from disk (ms) | 899 | 3022 | 3.36x |  |
| GPU memory (MB) | 390 | 453 | 1.16x |  |
| File size (MB) | 429 | 491 | 1.15x |  |
| First token (ms), 128-token prompt | 93.6 | 2233 | 23.86x | 22.94 to 25.08 |
| Tokens per second, 128-token prompt | 126 | 37.3 | 0.30x | 0.29 to 0.30 |
| First token (ms), 512-token prompt | 367 | 9401 | 25.59x | 24.33 to 26.66 |
| Tokens per second, 512-token prompt | 116 | 36.2 | 0.31x | 0.30 to 0.31 |
| First token (ms), 1024-token prompt | 776 | 18657 | 24.06x | 22.63 to 26.14 |
| Tokens per second, 1024-token prompt | 105 | 34.8 | 0.33x | 0.30 to 0.34 |
