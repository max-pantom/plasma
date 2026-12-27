# Wish: pulse-attention (step 2, speed round 2, part 2)

Goal: decode at least 1.2x WebLLM with a 512-token prompt too, and less attention time in long prefills.
Why: Max approved the order prefill, then decode. The prefill profile shows attention at about 223 ms of a 512-token prefill, and decode falls from 96 tok/s (128) to 71 (512) as the cache grows.
Proof: the same locked step 2 proof as pulse-prefill (`lock-sha`).
Metric: decode tok/s, 512-token prompt, Chromium, against WebLLM in the same session.
Baseline (locked benchmark, load average about 2.3): 71.1 vs 68.4 (1.04x). Also 128-token decode 96.3 vs 78.6, prefill 512 569.8 tok/s, memory 856 MB, load 1716 ms: none may get worse beyond noise.
Ladder: 1.2x WebLLM (82) -> 1.5x (103).
Equivalence, allowed and off-limits: as in `.wish/pulse-prefill/wish.md`.
Budget: 1 hour or 20 tries (Max's .wish.json). Report viz: on.
