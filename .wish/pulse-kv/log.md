# pulse-kv tries

Lock: `0374ac0d4630b3ecf9c31f0d394ac4dd67a14024`. Baseline repeat2000_ttft_ms 1405.

| # | idea | polish or rethink | before → after | equivalence | kept |
|---|---|---|---|---|---|
| 1 | Resume f32 prefixes, IndexedDB Blobs (15/17, both corruption checks failed) | rethink | 1405 → 36.8 | PASS | no |
| 2 | Resume f32 prefixes with checked Cache Storage responses (17/17) | rethink | 1405 → 39.3 | PASS | yes |
| 3 | Use the decode graph for a single remaining row (17/17) | rethink | 39.3 → 10.3 | PASS | yes |

## Independent review follow-up on 8ec9a08

Bound the saved identity to the loaded WASM, manifest and WGSL, capped snapshots at one active and one replaceable staged copy, recovered invalid indexes, disabled saving without reuse and validated save options. No new optimization attempt. The original two final measurements above remain the wish record.

Blood check passed. Pulse --full passed for tied and untied output. One --final run retained the 100× rung. New prompts were slower in absolute terms than the original baseline (1742 vs 1518 ms), with a 1.01 ratio against reuse disabled in this run.

metric=repeat2000_ttft_ms:12 disk2000_ttft_ms:123 chat_ttft_ms:54 new2000_ttft_ms:1742 repeat512_ttft_ms:10 repeat3900_ttft_ms:15 interleaved2000_ttft_ms:1851 new_vs_off:1.01 equivalence=PASS features=17/17 violations=0 cases=21/21 heldout=7/7
