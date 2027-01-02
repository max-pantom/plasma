# Wish: pulse-json (JSON that always matches a JSON Schema)

Accepted by the owner on 2027-01-01. Skill version: 0.3.0. Stacked on pulse-ai-sdk's final commit `0a5dcd9`.
Lock commit: `ac1aa20c85e74a667827e90a49bf194ee837ab41` (`tests/locked/pulse-json/`, `bench/pulse-json/`).
Entry points: `tests/locked/pulse-json/run.sh` and `bench/pulse-json/run.sh`.

## Card
- Goal: a finished answer given a schema always matches it, on the first try.
- Now: 19 of 32 answers valid with the schema written into the prompt by hand (17/20 easy, 2/12 harder).
- Target: 0 of 32 invalid, and 0 invalid in 10,000 random runs without a GPU.
- Proof: schema and matcher checks judged by ajv with held-back schemas, GPU checks, and equivalence and speed of
  ordinary generation. The implementation may not use ajv.
- Decisions: cut-off JSON throws an error carrying the partial text; the schema is added to the prompt, with an option
  to turn that off; the checker is TypeScript, loaded only when `schema` is used. Budget: 3 hours or 40 tries.
- Notes: valid does not mean correct. The card estimated JSON mode at about 30% slower.

## Baseline (lock, unmodified package)
2/29 locked checks, equivalence PASS (two runs). The 2 that passed cover cut-off behaviour the AI SDK already gives.
Breaking the output on purpose made equivalence FAIL in both proofs. The harness was first run against a throwaway stub.

## Result: hit
29/29, equivalence PASS: 32/32 card prompts and 12/12 held-back prompts valid.
Ordinary generation: same token ids; decode and first-token speed within the 0.97 limit of the `bench` proof.
Size (gzip): checker 6,670 of 8,192 bytes; main entry 5,431 of 5,663; packed 2,289,076 of 2,307,324.
JSON mode speed: about 86 against 112 tokens per second (23% slower), from a separate probe, not the locked proof.
Also passing: typecheck, `npm test` 19/19, `scripts/verify-packages.sh`, the pulse-ai-sdk proof 34/34.

## Found after the target: a default Vite app failed to build
The engine loaded the checker with a lazy `import()`, which also ran inside the Web Worker. Vite's default Worker format
cannot split code, so the build failed. `verify-packages.sh` caught it. The locked proof did not, because its Vite config
sets `worker.format: "es"`. Fixed in try 4: the main thread still loads the checker only when `schema` is used; the
Worker includes it from the start.
