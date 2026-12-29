# Wish: pulse-kv (repeat prompts and ongoing chats start almost instantly)

Accepted by Max on 2026-12-27. Skill version: 0.3.0.
Lock commit: `0374ac0d4630b3ecf9c31f0d394ac4dd67a14024` (`bench/pulse-kv/`). Entry point: `bench/pulse-kv/run.sh` (`--final` also requires every feature).

## Card
- Goal: time to first token when a prompt repeats or a chat continues drops to near zero.
- Now (card, Chromium, median of 5): 339 ms at 512 tokens, 1549 ms at 2000, 3503 ms at 3900.
- Targets at 2000 tokens (card): 2x 0.77 s, 10x 0.15 s, 100x 0.015 s. 10x looks reachable, 100x does not.
- Proof: locked benchmark + reuse-versus-fresh equivalence + held-out prompts + 17 feature checks.
- Behaviour: in-memory reuse on by default. Saving to disk off unless the app turns it on, with a size limit and a clear function.
- Off-limits: existing bench/ and tests/locked/ files, speed on new prompts, demo look.
- Budget: 1 hour or 20 tries (from .wish.json).

## Baseline (first proof run at the lock, unmodified engine)
Headline: repeat2000_ttft_ms = **1405** (run 2: 1410). Ladder from this number: 2x 702 ms, 10x 140 ms, 100x 14 ms.
It is 9% below the card's 1549 ms; 3900 tokens is 11% below the card's 3503 ms.

| ms, median of 5 | run 1 | run 2 |
|---|---|---|
| repeat512 | 321 | 329 |
| repeat2000 | 1405 | 1410 |
| repeat3900 | 3124 | 3122 |
| interleaved2000 | 1453 | 1411 |
| chat (~2000 tokens + new turn) | 1631 | 1541 |
| disk2000 (fresh page) | 1280 | 1296 |
| new2000 | 1518 | 1448 |
| new vs reuse-off | 1.02 | 1.02 |

Both runs: equivalence PASS, features 1/17 (only save-off-writes-nothing), violations 0.

## Public API the proof tests (the implementer must match it)
- `load({ reuseKv = true, saveKv = false })`; `saveKv`: `true` or `{ maxBytes }` (default 256 MiB in total across entries).
- `generate()` results: `stats.reusedTokens` (prompt tokens whose KV was not recomputed; 0 if none). `stats.promptTokens` stays the full prompt length. Everything else is unchanged.
- `engine.logits(promptIds, { reuse: true })` returns final-position logits using reuse exactly as generate would; without the option it stays a full fresh computation.
- With `saveKv` on, a completed `generate()` is saved in the background; `await engine.kvSaved()` resolves when pending saves are finished. A later load of the same model (new page) uses the longest saved matching prefix when it beats memory.
- Exports from `pulse.js`: `clearSavedKv()` deletes every saved entry; `savedKvBytes()` returns the total bytes stored.
- Saved entries are only ever used for the same model file (URL plus size/ETag), `tiedOutput`, and a compatible layout; a corrupt, truncated or mismatched entry is ignored, never an error.

How the proof reads it: `reusedTokens` must be at most min(prompt length - 1, true common prefix with anything run before), and to count as a feature at least that minus 128. Pages that expect disk reuse load with `saveKv` on.

## Measurement notes
- A saved 2000-token cache is 49 MB (24,576 bytes per token, f32); Cache Storage reads it in about 27 ms and writes it in about 76 ms.
- New prompts do not get faster.
- bench/step2 repeats prompts that share a chat prefix in one engine: compare it with WebLLM using `reuseKv: false`.
- TTFT here is wall time around `generate()` until the first `onToken`.
- A full proof run takes about 155 s on the unchanged engine; selftest about 450 s.

## Known limits of the proof
- The reuse-off reference is the engine under test. Only two anchor prompts tie it to outputs made without Pulse (step 2 golden); run tests/locked/step2 as well.
- A response cache that replays output for an identical prompt would look fast in the repeat timings. The chat timing does not allow it (a new turn each round), but repeat and disk timings replay one prompt. Review the diff for it.
- Model identity is tested by URL only: a changed size or ETag at the same URL is not tested.
- The 256 MiB default limit is not tested (only an explicit 12 MB limit). Quota errors are not tested.
- Corruption means damaged bytes in the second half of each stored binary of 1 KiB or more, or truncation to half, in Cache Storage, IndexedDB or OPFS. Damaged metadata strings are not tested.
- New-prompt speed is compared with reuseKv: false in the same session (`--final`: at most 1.10x), with saving off. A slowdown that hits both, or the cost of saving, is not caught: compare new2000 with the baseline above.
- Seeded sampling must match the reuse-off engine exactly; there is no near-tie rule for it.
- abort-during-prefill aborts after 90 ms; a much faster prefill could finish first and fail the case.
- The chat timing is noisier than the others (spread about 15%).
