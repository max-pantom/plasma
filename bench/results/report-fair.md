# Plasma step 1 - benchmark report

| | |
|---|---|
| Date/time (WAT, UTC+1) | 2026-12-27 07:11:50 |
| Machine | Mac16,10, Apple M4, 10 cores, 16 GB, macOS 27.0.1 |
| Blood | blood 0.0.23 (#d1b78d0b, store vintage #ce5d0f30) |
| Plasma | plasma-tok 0.1.0 (Blood 0.0.23) |
| Rivals | Hugging Face tokenizers 1.0.1, tiktoken 0.14.0 |
| Threads | one-core rows: every rival 1 thread (tiktoken num_threads=1; HF RAYON_NUM_THREADS=1 + set_max_threads(1)); Plasma --threads 1. All-core rows: every rival gets the thread count Plasma reports using with --threads 0 (explicit: tiktoken num_threads=N, HF RAYON_NUM_THREADS=N + set_max_threads(N)) |
| Load average at start / end | [3.369140625, 3.63623046875, 4.140625] / [3.5166015625, 3.68701171875, 4.07958984375] (1, 5, 15 min) |
| Input | wikitext-103 train, first ~120 MB cut at a newline, 64 KiB chunks cut at a newline, batches of 1024 chunks |

## Encode throughput (median of runs after 1 warm-up; spread = min..max)

`cores busy` = process CPU time / wall time around the encode section: ~1.0 proves a one-core row really used one core.

| vocab | tool | threads (requested / reported) | cores busy | MB/s | Mtokens/s | spread (s) |
|---|---|---|---|---|---|---|
| gpt2-json | Plasma | 1 | n/a | 158.2 | 34.90 | 0.723..0.800 |
| gpt2-json | Plasma | 10 | n/a | 1645.7 | 363.05 | 0.072..0.085 |
| gpt2-json | HF tokenizers (gpt2-json) | 1 / 1 | 1.00 | 122.3 | 26.99 | 0.967..1.009 |
| gpt2-json | HF tokenizers (gpt2-json) | 10 / 10 | 2.07 | 243.6 | 53.73 | 0.482..0.522 |
| gpt2-json | HF tokenizers (gpt2-json, engine-only (no Python id list)) | 1 / 1 | 0.99 | 215.0 | 47.42 | 0.526..0.613 |
| gpt2-json | HF tokenizers (gpt2-json, engine-only (no Python id list)) | 10 / 10 | 8.11 | 1596.8 | 352.26 | 0.071..0.085 |
| gpt2-json | tiktoken (gpt2-tt) | 1 / 1 | 1.00 | 14.3 | 3.16 | 8.250..8.682 |
| gpt2-json | tiktoken (gpt2-tt) | 10 / 10 | 8.22 | 49.2 | 10.86 | 2.270..2.478 |
| gpt2-tt | Plasma | 1 | n/a | 151.4 | 33.39 | 0.754..0.800 |
| gpt2-tt | Plasma | 10 | n/a | 1097.6 | 242.13 | 0.090..0.127 |
| gpt2-tt | HF tokenizers (gpt2-json) | 1 / 1 | 1.00 | 121.4 | 26.78 | 0.969..1.015 |
| gpt2-tt | HF tokenizers (gpt2-json) | 10 / 10 | 2.07 | 246.3 | 54.33 | 0.486..0.489 |
| gpt2-tt | HF tokenizers (gpt2-json, engine-only (no Python id list)) | 1 / 1 | 1.00 | 230.8 | 50.92 | 0.518..0.528 |
| gpt2-tt | HF tokenizers (gpt2-json, engine-only (no Python id list)) | 10 / 10 | 8.71 | 1843.7 | 406.72 | 0.064..0.069 |
| gpt2-tt | tiktoken (gpt2-tt) | 1 / 1 | 1.00 | 14.2 | 3.12 | 8.342..8.676 |
| gpt2-tt | tiktoken (gpt2-tt) | 10 / 10 | 8.15 | 53.9 | 11.88 | 2.135..2.717 |
| cl100k | Plasma | 1 | n/a | 147.3 | 32.80 | 0.806..0.844 |
| cl100k | Plasma | 10 | n/a | 1355.9 | 301.82 | 0.086..0.095 |
| cl100k | tiktoken (cl100k) | 1 / 1 | 1.00 | 12.2 | 2.71 | 9.714..10.650 |
| cl100k | tiktoken (cl100k) | 10 / 10 | 8.18 | 45.9 | 10.21 | 2.591..2.705 |
| cl100k | HF tokenizers (cl100k-hf) | 1 / 1 | 0.99 | 113.8 | 25.33 | 1.034..1.118 |
| cl100k | HF tokenizers (cl100k-hf) | 10 / 10 | 2.09 | 228.1 | 50.76 | 0.519..0.531 |
| cl100k | HF tokenizers (cl100k-hf, engine-only (no Python id list)) | 1 / 1 | 0.97 | 179.9 | 40.04 | 0.638..0.779 |
| cl100k | HF tokenizers (cl100k-hf, engine-only (no Python id list)) | 10 / 10 | 6.46 | 1108.7 | 246.80 | 0.100..0.119 |
| o200k | Plasma | 1 | n/a | 121.4 | 26.78 | 0.949..1.006 |
| o200k | Plasma | 10 | n/a | 1144.2 | 252.46 | 0.102..0.114 |
| o200k | tiktoken (o200k) | 1 / 1 | 1.00 | 16.4 | 3.61 | 7.300..7.436 |
| o200k | tiktoken (o200k) | 10 / 10 | 7.70 | 67.5 | 14.90 | 1.707..1.916 |
| o200k | HF tokenizers (o200k-hf) | 1 / 1 | 1.00 | 98.5 | 21.74 | 1.207..1.260 |
| o200k | HF tokenizers (o200k-hf) | 10 / 10 | 2.33 | 230.2 | 50.79 | 0.516..0.524 |
| o200k | HF tokenizers (o200k-hf, engine-only (no Python id list)) | 1 / 1 | 0.99 | 145.3 | 32.07 | 0.809..0.872 |
| o200k | HF tokenizers (o200k-hf, engine-only (no Python id list)) | 10 / 10 | 7.92 | 1244.1 | 274.51 | 0.094..0.105 |
| llama3 | Plasma | 1 | n/a | 130.3 | 28.99 | 0.910..0.926 |
| llama3 | Plasma | 10 | n/a | 1196.2 | 266.03 | 0.095..0.111 |
| llama3 | HF tokenizers (llama3) | 1 / 1 | 1.00 | 110.4 | 24.56 | 1.038..1.100 |
| llama3 | HF tokenizers (llama3) | 10 / 10 | 2.19 | 234.0 | 52.05 | 0.504..0.607 |
| llama3 | HF tokenizers (llama3, engine-only (no Python id list)) | 1 / 1 | 1.00 | 170.1 | 37.83 | 0.689..0.713 |
| llama3 | HF tokenizers (llama3, engine-only (no Python id list)) | 10 / 10 | 7.10 | 1200.0 | 266.88 | 0.090..0.116 |
| qwen2.5 | Plasma | 1 | n/a | 123.5 | 28.41 | 0.927..1.017 |
| qwen2.5 | Plasma | 10 | n/a | 1188.8 | 273.60 | 0.097..0.121 |
| qwen2.5 | HF tokenizers (qwen2.5) | 1 / 1 | 0.99 | 99.5 | 22.91 | 1.186..1.238 |
| qwen2.5 | HF tokenizers (qwen2.5) | 10 / 10 | 2.22 | 220.5 | 50.74 | 0.525..0.550 |
| qwen2.5 | HF tokenizers (qwen2.5, engine-only (no Python id list)) | 1 / 1 | 0.99 | 153.0 | 35.21 | 0.763..0.814 |
| qwen2.5 | HF tokenizers (qwen2.5, engine-only (no Python id list)) | 10 / 10 | 6.64 | 1010.6 | 232.58 | 0.099..0.135 |

One-core thread check: every one-core rival row used about one core (cpu/wall 0.97..1.00).

## Throughput ratios vs the FASTER rival of the same vocabulary (all measured rivals and variants)

| vocab | Plasma 1T / best rival 1T (target 1.5x, stretch 2x) | best rival (1T) | Plasma all cores / best rival same threads (target 1.5x, stretch 2x) | best rival (all cores) |
|---|---|---|---|---|
| gpt2-json | 0.74x MISS  | HF tokenizers (gpt2-json, engine-only (no Python id list)) 215.0 MB/s | 1.03x MISS  | HF tokenizers (gpt2-json, engine-only (no Python id list)) 1596.8 MB/s |
| gpt2-tt | 0.66x MISS  | HF tokenizers (gpt2-json, engine-only (no Python id list)) 230.8 MB/s | 0.60x MISS  | HF tokenizers (gpt2-json, engine-only (no Python id list)) 1843.7 MB/s |
| cl100k | 0.82x MISS  | HF tokenizers (cl100k-hf, engine-only (no Python id list)) 179.9 MB/s | 1.22x MISS  | HF tokenizers (cl100k-hf, engine-only (no Python id list)) 1108.7 MB/s |
| o200k | 0.84x MISS  | HF tokenizers (o200k-hf, engine-only (no Python id list)) 145.3 MB/s | 0.92x MISS  | HF tokenizers (o200k-hf, engine-only (no Python id list)) 1244.1 MB/s |
| llama3 | 0.77x MISS  | HF tokenizers (llama3, engine-only (no Python id list)) 170.1 MB/s | 1.00x MISS  | HF tokenizers (llama3, engine-only (no Python id list)) 1200.0 MB/s |
| qwen2.5 | 0.81x MISS  | HF tokenizers (qwen2.5, engine-only (no Python id list)) 153.0 MB/s | 1.18x MISS  | HF tokenizers (qwen2.5, engine-only (no Python id list)) 1010.6 MB/s |

End-to-end `plasma-tok count` (process start + load + encode of the whole file, single run): gpt2-json 0.96 s, gpt2-tt 1.05 s, cl100k 1.19 s, o200k 1.20 s, llama3 1.24 s, qwen2.5 1.15 s

## Short-input latency (~1 KB prompts, 4000 distinct prompts x runs; Python-call overhead is inside the rival numbers)

| vocab | tool | p50 us | p99 us | ratio p50 | ratio p99 | target <= 0.67 |
|---|---|---|---|---|---|---|
| gpt2-json | Plasma | 7.3 | 37.2 | 0.91 | 1.51 | MISS |
| gpt2-json | HF tokenizers (gpt2-json) | 8.0 | 24.6 | | | |
| gpt2-json | tiktoken (gpt2-tt) | 56.1 | 131.6 | | | |
| gpt2-tt | Plasma | 5.6 | 20.6 | 0.72 | 1.15 | MISS |
| gpt2-tt | HF tokenizers (gpt2-json) | 7.8 | 17.9 | | | |
| gpt2-tt | tiktoken (gpt2-tt) | 55.6 | 100.6 | | | |
| cl100k | Plasma | 5.5 | 17.3 | 0.69 | 1.27 | MISS |
| cl100k | tiktoken (cl100k) | 64.5 | 99.7 | | | |
| cl100k | HF tokenizers (cl100k-hf) | 8.0 | 13.6 | | | |
| o200k | Plasma | 6.6 | 20.2 | 0.72 | 1.34 | MISS |
| o200k | tiktoken (o200k) | 49.0 | 77.0 | | | |
| o200k | HF tokenizers (o200k-hf) | 9.2 | 15.2 | | | |
| llama3 | Plasma | 7.0 | 23.2 | 0.87 | 1.83 | MISS |
| llama3 | HF tokenizers (llama3) | 8.0 | 12.7 | | | |
| qwen2.5 | Plasma | 6.9 | 19.7 | 0.81 | 1.31 | MISS |
| qwen2.5 | HF tokenizers (qwen2.5) | 8.5 | 15.0 | | | |

## Vocabulary load time (median of 7)

| vocab | Plasma s | rival s | ratio | target <= 0.67 |
|---|---|---|---|---|
| gpt2-json | 0.0102 | 0.0437 (tiktoken (gpt2-tt)) | 0.23 | MET |
| gpt2-json | | HF tokenizers (gpt2-json) 0.1141 s; tiktoken (gpt2-tt) 0.0437 s | | |
| gpt2-tt | 0.0068 | 0.0437 (tiktoken (gpt2-tt)) | 0.16 | MET |
| gpt2-tt | | HF tokenizers (gpt2-json) 0.1135 s; tiktoken (gpt2-tt) 0.0437 s | | |
| cl100k | 0.0094 | 0.0900 (tiktoken (cl100k)) | 0.10 | MET |
| cl100k | | tiktoken (cl100k) 0.0900 s; HF tokenizers (cl100k-hf) 0.2508 s | | |
| o200k | 0.0148 | 0.1913 (tiktoken (o200k)) | 0.08 | MET |
| o200k | | tiktoken (o200k) 0.1913 s; HF tokenizers (o200k-hf) 0.5957 s | | |
| llama3 | 0.0181 | 0.4197 (HF tokenizers (llama3)) | 0.04 | MET |
| qwen2.5 | 0.0169 | 0.3921 (HF tokenizers (qwen2.5)) | 0.04 | MET |

## Peak resident memory encoding the file (`/usr/bin/time -l`, single run, 1 thread)

| vocab | Plasma MB | Plasma all-cores MB | rivals MB | ratio vs the lowest-memory rival (1 thread) | target <= 0.8 |
|---|---|---|---|---|---|
| gpt2-json | 316 | 352 | gpt2-json:1t 678, gpt2-json:all 775, gpt2-tt:1t 1095, gpt2-tt:all 1160 | 0.47 | MET |
| gpt2-tt | 291 | 323 | gpt2-json:1t 683, gpt2-json:all 770, gpt2-tt:1t 1096, gpt2-tt:all 1163 | 0.43 | MET |
| cl100k | 303 | 336 | cl100k:1t 1116, cl100k:all 1154, cl100k-hf:1t 719, cl100k-hf:all 814 | 0.42 | MET |
| o200k | 328 | 360 | o200k:1t 1152, o200k:all 1233, o200k-hf:1t 768, o200k-hf:all 850 | 0.43 | MET |
| llama3 | 331 | 361 | llama3:1t 781, llama3:all 884 | 0.42 | MET |
| qwen2.5 | 331 | 367 | qwen2.5:1t 749, qwen2.5:all 841 | 0.44 | MET |

## Hot-path allocations (after warm-up, reused output buffer, ~1 KB prompts)

| vocab | heap allocs / call | buffer copies / call | target 0 |
|---|---|---|---|
| gpt2-json | 0.0 | 0 | MET |
| gpt2-tt | 0.0 | 0 | MET |
| cl100k | 0.0 | 0 | MET |
| o200k | 0.0 | 0 | MET |
| llama3 | 0.0 | 0 | MET |
| qwen2.5 | 0.0 | 0 | MET |

## WASM

Module (without vocabulary): 659825 bytes raw, 229651 bytes `gzip -9` (224.3 KB, target <= 300 KB: MET). Vocabulary files (separate): gpt2-json 1.4 MB, gpt2-tt 0.8 MB, cl100k 1.7 MB, o200k 3.6 MB, llama3 9.1 MB, qwen2.5 7.0 MB.

| vocab | tool (Node v22.23.3) | MB/s | vs Plasma native 1T | vs best JS/WASM rival |
|---|---|---|---|---|
| gpt2-json | Plasma WASM | 29.0 | 0.17x MISS | 4.40x MET |
| gpt2-json | Plasma native 1T (same 7999765-byte input) | 171.2 | | |
| gpt2-json | hf-js | 1.3 | | |
| gpt2-json | js-tiktoken | 3.4 | | |
| gpt2-json | tiktoken-wasm | 6.6 | | |
| o200k | Plasma WASM | 24.0 | 0.20x MISS | 5.99x MET |
| o200k | Plasma native 1T (same 7999765-byte input) | 118.7 | | |
| o200k | hf-js | 1.2 | | |
| o200k | js-tiktoken | 2.6 | | |
| o200k | tiktoken-wasm | 4.0 | | |
| cl100k | Plasma WASM | 34.7 | 0.33x MISS | 7.78x MET |
| cl100k | Plasma native 1T (same 7999765-byte input) | 103.9 | | |
| cl100k | hf-js | 1.2 | | |
| cl100k | js-tiktoken | 3.2 | | |
| cl100k | tiktoken-wasm | 4.5 | | |
| qwen2.5 | Plasma WASM | 27.2 | 0.20x MISS | 22.41x MET |
| qwen2.5 | Plasma native 1T (same 7999765-byte input) | 135.8 | | |
| qwen2.5 | hf-js | 1.2 | | |

Browser (Chrome/Safari) numbers were not collected by this script; use the demo page's own timing readout. The Node numbers above run the same V8/JavaScriptCore-class WASM engine used by Chrome (V8) only.

## Rival timing cross-check (one thread, same 64 KiB chunks; is the batch figure the tool's real speed?)

| rival | variant | MB/s | cores busy | note |
|---|---|---|---|---|
| cl100k | batch | 11.2 | 0.99 | the harness path (encode_ordinary_batch / encode_batch with Python ids), 1 thread (1.00x of batch) |
| cl100k | loop | 11.4 | 0.99 | one call per chunk, warm encoder, Python ids (1.02x of batch) |
| cl100k | numpy | 12.1 | 0.99 | tiktoken encode_to_numpy: no Python list of ids is built (1.08x of batch) |
| cl100k-hf | batch | 108.0 | 0.98 | the harness path (encode_ordinary_batch / encode_batch with Python ids), 1 thread (1.00x of batch) |
| cl100k-hf | batch_count_only | 183.7 | 0.99 | HF engine only: len(Encoding), no Python list of ids is built (1.70x of batch) |
| cl100k-hf | loop | 112.7 | 1.00 | one call per chunk, warm encoder, Python ids (1.04x of batch) |
| gpt2-json | batch | 123.8 | 1.00 | the harness path (encode_ordinary_batch / encode_batch with Python ids), 1 thread (1.00x of batch) |
| gpt2-json | batch_count_only | 209.3 | 0.99 | HF engine only: len(Encoding), no Python list of ids is built (1.69x of batch) |
| gpt2-json | loop | 119.1 | 0.99 | one call per chunk, warm encoder, Python ids (0.96x of batch) |
| gpt2-tt | batch | 14.8 | 1.00 | the harness path (encode_ordinary_batch / encode_batch with Python ids), 1 thread (1.00x of batch) |
| gpt2-tt | loop | 14.3 | 0.99 | one call per chunk, warm encoder, Python ids (0.97x of batch) |
| gpt2-tt | numpy | 15.4 | 1.00 | tiktoken encode_to_numpy: no Python list of ids is built (1.04x of batch) |
| llama3 | batch | 118.8 | 1.00 | the harness path (encode_ordinary_batch / encode_batch with Python ids), 1 thread (1.00x of batch) |
| llama3 | batch_count_only | 205.9 | 1.00 | HF engine only: len(Encoding), no Python list of ids is built (1.73x of batch) |
| llama3 | loop | 118.3 | 1.00 | one call per chunk, warm encoder, Python ids (1.00x of batch) |
| o200k | batch | 17.9 | 1.00 | the harness path (encode_ordinary_batch / encode_batch with Python ids), 1 thread (1.00x of batch) |
| o200k | loop | 18.4 | 1.00 | one call per chunk, warm encoder, Python ids (1.03x of batch) |
| o200k | numpy | 19.0 | 0.99 | tiktoken encode_to_numpy: no Python list of ids is built (1.06x of batch) |
| o200k-hf | batch | 106.2 | 1.00 | the harness path (encode_ordinary_batch / encode_batch with Python ids), 1 thread (1.00x of batch) |
| o200k-hf | batch_count_only | 167.1 | 1.00 | HF engine only: len(Encoding), no Python list of ids is built (1.57x of batch) |
| o200k-hf | loop | 103.7 | 1.00 | one call per chunk, warm encoder, Python ids (0.98x of batch) |
| qwen2.5 | batch | 111.5 | 1.00 | the harness path (encode_ordinary_batch / encode_batch with Python ids), 1 thread (1.00x of batch) |
| qwen2.5 | batch_count_only | 180.8 | 1.00 | HF engine only: len(Encoding), no Python list of ids is built (1.62x of batch) |
| qwen2.5 | loop | 108.4 | 1.00 | one call per chunk, warm encoder, Python ids (0.97x of batch) |

## Rival id parity (Hugging Face tokenizer.json vs tiktoken, same vocabulary; checked before the HF files were timed)

| HF file vs tiktoken | valid-UTF-8 corpus docs | mismatches (special-token text as plain text) | mismatches (HF default call, as timed) | mismatches (special tokens recognised) | 120 MB file: chunks / tokens | 120 MB mismatching chunks | verdict |
|---|---|---|---|---|---|---|---|
| cl100k-hf vs cl100k | 677 (+19 invalid-UTF-8 skipped) | 0 | 64 | 18 | 1819 / 26711649 | 0 | ids identical to tiktoken (like-for-like) |
| o200k-hf vs o200k | 677 (+19 invalid-UTF-8 skipped) | 0 | 21 | 0 | 1819 / 26478023 | 0 | ids identical to tiktoken (like-for-like) |

The non-zero default/allow counts are documents containing special-token text (all of them: see rival_parity.json); special tokens only in the HF file: {'cl100k-hf': ['<|im_end|>', '<|im_start|>'], 'o200k-hf': []}. Excluded rivals: none.

## Target scoreboard

| target | vocab | measured | threshold | verdict |
|---|---|---|---|---|
| native single-thread throughput | gpt2-json | 0.74 x | >= 1.5 | MISS |
| native multi-thread throughput | gpt2-json | 1.03 x | >= 1.5 | MISS |
| native single-thread throughput | gpt2-tt | 0.66 x | >= 1.5 | MISS |
| native multi-thread throughput | gpt2-tt | 0.60 x | >= 1.5 | MISS |
| native single-thread throughput | cl100k | 0.82 x | >= 1.5 | MISS |
| native multi-thread throughput | cl100k | 1.22 x | >= 1.5 | MISS |
| native single-thread throughput | o200k | 0.84 x | >= 1.5 | MISS |
| native multi-thread throughput | o200k | 0.92 x | >= 1.5 | MISS |
| native single-thread throughput | llama3 | 0.77 x | >= 1.5 | MISS |
| native multi-thread throughput | llama3 | 1.00 x | >= 1.5 | MISS |
| native single-thread throughput | qwen2.5 | 0.81 x | >= 1.5 | MISS |
| native multi-thread throughput | qwen2.5 | 1.18 x | >= 1.5 | MISS |
| latency p50 | gpt2-json | 0.91 x | <= 0.67 | MISS |
| latency p99 | gpt2-json | 1.51 x | <= 0.67 | MISS |
| latency p50 | gpt2-tt | 0.72 x | <= 0.67 | MISS |
| latency p99 | gpt2-tt | 1.15 x | <= 0.67 | MISS |
| latency p50 | cl100k | 0.69 x | <= 0.67 | MISS |
| latency p99 | cl100k | 1.27 x | <= 0.67 | MISS |
| latency p50 | o200k | 0.72 x | <= 0.67 | MISS |
| latency p99 | o200k | 1.34 x | <= 0.67 | MISS |
| latency p50 | llama3 | 0.87 x | <= 0.67 | MISS |
| latency p99 | llama3 | 1.83 x | <= 0.67 | MISS |
| latency p50 | qwen2.5 | 0.81 x | <= 0.67 | MISS |
| latency p99 | qwen2.5 | 1.31 x | <= 0.67 | MISS |
| vocabulary load time | gpt2-json | 0.23 x | <= 0.67 | MET |
| vocabulary load time | gpt2-tt | 0.16 x | <= 0.67 | MET |
| vocabulary load time | cl100k | 0.10 x | <= 0.67 | MET |
| vocabulary load time | o200k | 0.08 x | <= 0.67 | MET |
| vocabulary load time | llama3 | 0.04 x | <= 0.67 | MET |
| vocabulary load time | qwen2.5 | 0.04 x | <= 0.67 | MET |
| peak memory | gpt2-json | 0.47 x | <= 0.8 | MET |
| peak memory | gpt2-tt | 0.43 x | <= 0.8 | MET |
| peak memory | cl100k | 0.42 x | <= 0.8 | MET |
| peak memory | o200k | 0.43 x | <= 0.8 | MET |
| peak memory | llama3 | 0.42 x | <= 0.8 | MET |
| peak memory | qwen2.5 | 0.44 x | <= 0.8 | MET |
| hot-path allocations | gpt2-json | 0.00 allocs/call | <= 0 | MET |
| hot-path allocations | gpt2-tt | 0.00 allocs/call | <= 0 | MET |
| hot-path allocations | cl100k | 0.00 allocs/call | <= 0 | MET |
| hot-path allocations | o200k | 0.00 allocs/call | <= 0 | MET |
| hot-path allocations | llama3 | 0.00 allocs/call | <= 0 | MET |
| hot-path allocations | qwen2.5 | 0.00 allocs/call | <= 0 | MET |
| WASM size gzip | - | 224.27 KB | <= 300 | MET |
| WASM throughput vs native | gpt2-json | 0.17 x | >= 0.8 | MISS |
| WASM throughput vs best in-browser rival | gpt2-json | 4.40 x | >= 2.0 | MET |
| WASM throughput vs native | o200k | 0.20 x | >= 0.8 | MISS |
| WASM throughput vs best in-browser rival | o200k | 5.99 x | >= 2.0 | MET |
| WASM throughput vs native | cl100k | 0.33 x | >= 0.8 | MISS |
| WASM throughput vs best in-browser rival | cl100k | 7.78 x | >= 2.0 | MET |
| WASM throughput vs native | qwen2.5 | 0.20 x | >= 0.8 | MISS |
| WASM throughput vs best in-browser rival | qwen2.5 | 22.41 x | >= 2.0 | MET |

23 of 51 target checks met.



## Old versus new (old = committed bench/results/report.json run of 2026-12-26T20:00, new = this run of 2026-12-27T07:11)

Old method: rivals tiktoken-only on cl100k/o200k; all-core rows used each library's default thread count. New method: HF tokenizers also on cl100k/o200k (ids proven equal to tiktoken), identical explicit thread counts, and the faster of each rival's measured variants. Plasma's own numbers differ between the two runs because the tokenizer build and the machine load differ; the old Plasma figure is shown so that change is visible.

| vocab | metric | old: Plasma | old: best rival | old ratio | new: Plasma | new: best rival | new ratio | verdict old -> new (target 1.5x / latency 0.67x) |
|---|---|---|---|---|---|---|---|---|
| gpt2-json | one core MB/s | 75.0 | HF tokenizers (gpt2-json) 128.5 (1t) | 0.58x | 158.2 | HF tokenizers (gpt2-json, engine-only (no Python id list)) 215.0 (1t:count) | 0.74x | MISS -> MISS |
| gpt2-json | all cores MB/s | 553.4 | HF tokenizers (gpt2-json) 252.6 (default) | 2.19x | 1645.7 | HF tokenizers (gpt2-json, engine-only (no Python id list)) 1596.8 (all:count) | 1.03x | MET -> MISS |
| gpt2-json | latency p50 (us, lower is better) | 14.3 | HF tokenizers (gpt2-json) 7.3 | 1.95x | 7.3 | HF tokenizers (gpt2-json) 8.0 | 0.91x | MISS -> MISS |
| gpt2-json | latency p99 (us, lower is better) | 23.8 | HF tokenizers (gpt2-json) 11.0 | 2.16x | 37.2 | HF tokenizers (gpt2-json) 24.6 | 1.51x | MISS -> MISS |
| gpt2-tt | one core MB/s | 95.0 | HF tokenizers (gpt2-json) 125.6 (1t) | 0.76x | 151.4 | HF tokenizers (gpt2-json, engine-only (no Python id list)) 230.8 (1t:count) | 0.66x | MISS -> MISS |
| gpt2-tt | all cores MB/s | 677.9 | HF tokenizers (gpt2-json) 246.2 (default) | 2.75x | 1097.6 | HF tokenizers (gpt2-json, engine-only (no Python id list)) 1843.7 (all:count) | 0.60x | MET -> MISS |
| gpt2-tt | latency p50 (us, lower is better) | 10.6 | HF tokenizers (gpt2-json) 7.4 | 1.44x | 5.6 | HF tokenizers (gpt2-json) 7.8 | 0.72x | MISS -> MISS |
| gpt2-tt | latency p99 (us, lower is better) | 22.7 | HF tokenizers (gpt2-json) 11.1 | 2.05x | 20.6 | HF tokenizers (gpt2-json) 17.9 | 1.15x | MISS -> MISS |
| cl100k | one core MB/s | 88.5 | tiktoken (cl100k) 12.3 (1t) | 7.19x | 147.3 | HF tokenizers (cl100k-hf, engine-only (no Python id list)) 179.9 (1t:count) | 0.82x | MET -> MISS |
| cl100k | all cores MB/s | 626.2 | tiktoken (cl100k) 43.3 (default) | 14.48x | 1355.9 | HF tokenizers (cl100k-hf, engine-only (no Python id list)) 1108.7 (all:count) | 1.22x | MET -> MISS |
| cl100k | latency p50 (us, lower is better) | 10.8 | tiktoken (cl100k) 65.5 | 0.17x | 5.5 | HF tokenizers (cl100k-hf) 8.0 | 0.69x | MET -> MISS |
| cl100k | latency p99 (us, lower is better) | 24.6 | tiktoken (cl100k) 100.8 | 0.24x | 17.3 | HF tokenizers (cl100k-hf) 13.6 | 1.27x | MET -> MISS |
| o200k | one core MB/s | 56.1 | tiktoken (o200k) 18.3 (1t) | 3.06x | 121.4 | HF tokenizers (o200k-hf, engine-only (no Python id list)) 145.3 (1t:count) | 0.84x | MET -> MISS |
| o200k | all cores MB/s | 395.3 | tiktoken (o200k) 62.6 (default) | 6.32x | 1144.2 | HF tokenizers (o200k-hf, engine-only (no Python id list)) 1244.1 (all:count) | 0.92x | MET -> MISS |
| o200k | latency p50 (us, lower is better) | 14.0 | tiktoken (o200k) 46.8 | 0.30x | 6.6 | HF tokenizers (o200k-hf) 9.2 | 0.72x | MET -> MISS |
| o200k | latency p99 (us, lower is better) | 29.8 | tiktoken (o200k) 71.0 | 0.42x | 20.2 | HF tokenizers (o200k-hf) 15.2 | 1.34x | MET -> MISS |
| llama3 | one core MB/s | 81.4 | HF tokenizers (llama3) 119.1 (1t) | 0.68x | 130.3 | HF tokenizers (llama3, engine-only (no Python id list)) 170.1 (1t:count) | 0.77x | MISS -> MISS |
| llama3 | all cores MB/s | 581.9 | HF tokenizers (llama3) 218.4 (default) | 2.66x | 1196.2 | HF tokenizers (llama3, engine-only (no Python id list)) 1200.0 (all:count) | 1.00x | MET -> MISS |
| llama3 | latency p50 (us, lower is better) | 11.8 | HF tokenizers (llama3) 7.7 | 1.52x | 7.0 | HF tokenizers (llama3) 8.0 | 0.87x | MISS -> MISS |
| llama3 | latency p99 (us, lower is better) | 23.8 | HF tokenizers (llama3) 11.0 | 2.16x | 23.2 | HF tokenizers (llama3) 12.7 | 1.83x | MISS -> MISS |
| qwen2.5 | one core MB/s | 60.7 | HF tokenizers (qwen2.5) 109.1 (1t) | 0.56x | 123.5 | HF tokenizers (qwen2.5, engine-only (no Python id list)) 153.0 (1t:count) | 0.81x | MISS -> MISS |
| qwen2.5 | all cores MB/s | 449.7 | HF tokenizers (qwen2.5) 225.5 (default) | 1.99x | 1188.8 | HF tokenizers (qwen2.5, engine-only (no Python id list)) 1010.6 (all:count) | 1.18x | MET -> MISS |
| qwen2.5 | latency p50 (us, lower is better) | 15.2 | HF tokenizers (qwen2.5) 8.2 | 1.87x | 6.9 | HF tokenizers (qwen2.5) 8.5 | 0.81x | MISS -> MISS |
| qwen2.5 | latency p99 (us, lower is better) | 26.5 | HF tokenizers (qwen2.5) 12.2 | 2.18x | 19.7 | HF tokenizers (qwen2.5) 15.0 | 1.31x | MISS -> MISS |
