# Wish: pulse-prefill (step 2, speed round 1)

Goal: Pulse reads prompts at least 1.2x as fast as WebLLM, and time to first token is at most 0.8x WebLLM's, on 128- and 512-token prompts.
Accepted by Max on 2026-12-27 ("lock the tests and benchmark, and kick off the prefill speed round").
Proof: `tests/locked/step2/` and `bench/step2/` at lock commit `24c69216ff20723bc020438e619d3e9c7c72a621` (first merged with the engine passing 20/20 prompts). Cell's proof at `039c397` stays locked.
Metric: prefill tok/s, 128-token prompt (prompt tokens / time to first token), Chromium, against WebLLM in the same session.

Baseline (provisional, load average about 2.2, docs/step-2-baseline.md):

| | Pulse | WebLLM | ratio | target |
|---|---|---|---|---|
| prefill tok/s, 128 | 255 | 1503 | 0.17x | >= 1.2x |
| prefill tok/s, 512 | 240 | 1482 | 0.16x | >= 1.2x |
| time to first token, 128 | 502 ms | 85 ms | 5.90x | <= 0.8x |

Must not get worse beyond noise: decode tok/s (98.4 at 128, 73.0 at 512), peak memory (852 MB, limit 0.8x WebLLM's 1259 MB), engine size (0.3 MB, limit 1 MB), load time.
Ladder: 2x baseline (510) -> WebLLM (1503) -> 1.2x WebLLM (1804).
Equivalence: `tests/locked/step2/run.sh` must pass for every kept try, with subgroups on and off, plus tests/unit/vein and tests/unit/pulse. Held-out prompts are never inspected.
Allowed: vein/, pulse/, pulse-text/, pulse-wasm/, tests/unit/, docs/. Off-limits: bench/, tests/locked/, plasma-tok*/, the GGUF file and its weights, the tolerance.
Budget: 1 hour or 20 tries (Max's .wish.json). Report viz: on.

## Continued (round 2)
Round 1 used 4 of 20 tries: 255 -> 635 tok/s at 128 tokens (0.43x WebLLM). 16 tries remain. Untried: f16, subgroup matmul, activations kept in registers, larger batches. Attention moved to its own wish, `pulse-attention`.

## Continued (round 3, last 4 tries)
Max approved the smaller tied model and a re-lock on 2026-12-27; the proof is now at `1c3891d6b78405936b35805536a502941158261c`. Rounds 1 and 2 used 16 of 20 tries: 255 -> about 1190 tok/s at 128 tokens (0.84x WebLLM) and about 1020 at 512 (0.67x), measured with the smaller model and the merged attention work. Targets, equivalence rules and limits are unchanged. 4 tries remain.
