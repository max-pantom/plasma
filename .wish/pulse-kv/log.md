# pulse-kv tries

Lock: `0374ac0d4630b3ecf9c31f0d394ac4dd67a14024`. Baseline repeat2000_ttft_ms 1405.

| # | idea | polish or rethink | before → after | equivalence | kept |
|---|---|---|---|---|---|
| 1 | Resume f32 prefixes, IndexedDB Blobs (15/17, both corruption checks failed) | rethink | 1405 → 36.8 | PASS | no |
| 2 | Resume f32 prefixes with checked Cache Storage responses (17/17) | rethink | 1405 → 39.3 | PASS | yes |
| 3 | Use the decode graph for a single remaining row (17/17) | rethink | 39.3 → 10.3 | PASS | yes |
