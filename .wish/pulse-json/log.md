| # | idea | polish or rethink | before → after | equivalence | kept |
|---|---|---|---|---|---|
| 1 | byte-level grammar of the schema, CPU picks the best allowed token | rethink | 2/29 → 28/29 | PASS | yes |
| 2 | refuse a minimum above the maximum (the one failing check) | polish | 28/29 → 29/29 | PASS | yes |
| - | after the target, not a try: readable error for tuple `items`, matcher test in `npm test`, docs | - | 29/29 → 29/29 | PASS | yes |
| 4 | pass the checker into the engine: no lazy import in the Worker (default Vite build failed) | rethink | 29/29 → 29/29 | PASS | yes (release blocker, metric unchanged) |
