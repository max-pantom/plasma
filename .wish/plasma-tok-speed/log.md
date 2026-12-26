# | idea | polish or rethink | before -> after (gpt2-json / cl100k MB/s, 1T) | equivalence | kept
|---|---|---|---|---|---|
| 0 | baseline | - | 27.5 / 62.5 | PASS | - |
| 1 | cache pair ranks in small-piece BPE (O(n) lookups per merge) | polish | 62.5 -> 70.5 cl100k (gpt2 27.5 -> 28.2) | PASS | kept |
| 2 | exact direct-mapped piece cache (8K entries, pieces <=16 B and <=4 tokens) | rethink | 28.2 -> 51.6 gpt2, 70.5 -> 76.4 cl100k | PASS | kept |
| 3 | cache 8K -> 32K entries | polish | 51.6 -> 66.1 gpt2, 76.4 -> 83.9 cl100k | PASS | kept |
