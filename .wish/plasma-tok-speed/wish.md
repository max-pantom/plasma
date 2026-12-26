# Wish: plasma-tok-speed

Goal: Plasma's native tokenizer beats the best rival on every locked benchmark (>= 1.5x single thread and multi thread, latency <= 0.67x, memory <= 0.8x, load <= 0.67x), with exact id equality to the references.
Proof: `bench/harness.py` + `tests/locked/*` (lock commit `5bae2a821f51a31151c651b33fe1293e30b275c0`, see `lock-sha`). Skill version 0.3.0.
Deviation: work happens on branch `step-1-tokenizer` (not `wish/<slug>`), as instructed by the build prompt.
Allowed: any change under plasma-tok/ and scripts/. Off-limits: bench/, tests/locked/.

## Baseline (first correct implementation, commit "NFC normalizer ..." ; single thread, 30 MB prefix of wikitext, machine busy: load 14-28)
| vocab | MB/s |
|---|---|
| gpt2-json | 27.5 |
| cl100k | 62.5 |
| o200k | 62.8 |
| llama3 | 62.7 |
| qwen2.5 | 25.9 |

Rival 1T: HF ~133 MB/s, tiktoken ~14-17. Target 1.5x HF 1T = ~200 MB/s.
Profile (cl100k): bpe_piece 49%, regex scanner 32%, encode_pieces (hash probe, UTF-8 check) 15%.
Per-try loop: `scripts/try.sh` (lock check, build, locked goldens, differential subset, throughput).
