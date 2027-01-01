| # | idea | polish or rethink | before → after | equivalence | kept |
|---|---|---|---|---|---|
| 1 | Cell: `smollm` digit splitting; allow byte tokens missing from the vocabulary | rethink | 0/2 → 0/2 (token cases 0/1122 → 1122/1122) | not run | yes |
| 2 | `llama` architecture, adjacent rotary pairs (new kernel), SmolLM default system prompt | rethink | 0/2 → 2/2 | PASS | yes |

- Try 2 keeps its "WIP" commit name: rewording it would have changed the lock commit made after it.
- After the loop: added the Vein unit check for `rope_cache_adjacent` (the existing suite refuses an untested kernel).
- `tests/unit/pulse/run.sh` fails before testing anything: the deploy script stamps `?v=` into `dist` and the test
  compares bytes with the source. It passed when run with unstamped copies. Not changed here.
