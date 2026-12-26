# | idea | polish or rethink | before -> after (gpt2-json / cl100k MB/s, 1T) | equivalence | kept
|---|---|---|---|---|---|
| 0 | baseline | - | 27.5 / 62.5 | PASS | - |
| 1 | cache pair ranks in small-piece BPE (O(n) lookups per merge) | polish | 62.5 -> 70.5 cl100k (gpt2 27.5 -> 28.2) | PASS | kept |
| 2 | exact direct-mapped piece cache (8K entries, pieces <=16 B and <=4 tokens) | rethink | 28.2 -> 51.6 gpt2, 70.5 -> 76.4 cl100k | PASS | kept |
| 3 | cache 8K -> 32K entries | polish | 51.6 -> 66.1 gpt2, 76.4 -> 83.9 cl100k | PASS | kept |
| 4 | ASCII fast-path pre-tokenizer (gpt2, cl100k, llama3, qwen; bails to the regex on any byte >= 0x80) | rethink | gpt2 66.1 -> 73.6, cl100k 83.9 -> 95.5, llama3 77.9 -> 86.1, qwen 57.9 -> 63.5 | PASS (goldens 14632, differential 60000, 0 mismatches) | kept |
| 5 | piece cache stores up to 8 tokens per entry (was 4) | polish | 73.5 -> 73.5 gpt2 | PASS | reverted (no gain) |
| 6 | interleave pair keys and values in one array (one cache line per probe) | polish | 73.6 -> 76.0 gpt2, 95.5 -> 93.3 cl100k | PASS | reverted (inside noise) |

Stopped after 6 tries: the profile shows what remains is BPE merging of cache-missing (rare) words (~47% on gpt2, pair-table lookups alone 23%) and the fast scanner (~23%); neither has a cheap win left, and the single-thread target (1.5x HF, about 200 MB/s) is out of reach of this design (final ~74-96 MB/s, i.e. 0.55-0.7x HF). Multi-thread passes (see report).
