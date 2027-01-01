# Pulse Q4_K_M for Qwen2.5

Accepted part A, full mode (.wish.json), wish 0.3.0. Owner requested the current branch.
Lock 8d20f5c41680b4c6807e11ba65c2b9992e8a9340. Budget 3 hours or 40 tries.
No model downloads. Explicit file or preferQuant only. Leave automatic selection unchanged.
Qwen3 and Llama are on hold. Preserve the public API and the current default model.

Goal is 4/8 pinned published headers accepted and 3/3 local generation configurations.
Local Qwen2.5-0.5B-Instruct A.gguf is FP16. llama-quantize produces a tied file
and a separate-output file. Test the latter with and without output tying.
The local files cover all published roles and types, with 32 layer assignments
different in each. No published Q4_K_M weights were run.

Run tests/locked/dx-models/prepare.sh once in fresh scratch and then run.sh --final.
Use GGML F32 expansion and llama.cpp CPU, 13 development and 7 held-out cases per
configuration. Apply Step 2 tolerances (top 50 maximum 0.10, RMSE 0.03, Pearson
at least 0.9999, greedy regret at most 0.05 with at most two ties per case and
eight per suite). Check exact legacy chat, generation, streams and seeded output
against 7b27acf. Require paired median times within 5% on 33 pairs.

## Baseline
Both runs gave 2/8 headers, 0/3 local configurations and exact equivalence.
Paired ratios for fresh TTFT, decode ms/token and repeat TTFT were
0.994/1.001/0.957 and 0.999/1.000/1.036. Corrupting the output failed equivalence.
The preliminary 8-header browser check cost ~16x layout alone, cold 1223 ms,
warm 441 ms. Individual latency measurements vary by over 10%. Use paired medians.
New proof files only. Existing bench and tests/locked stay read-only.
