# Fixed comparison protocol

A is Qwen's original Instruct weights in the official FP16 GGUF. B is the official Q4_0 file expanded exactly to F32. C removes B's separate Q8_0 head before expansion, so llama.cpp uses its F32 expansion of the Q4_0 embedding for output. Evaluate sequentially with libllama, Metal, F32 KV cache, flash attention disabled. The same token IDs, request order within each chunk, and model settings apply across A, B and C.

- English: 32 reproducibly sampled nonoverlapping 256-token blocks from WikiText-2 raw test, joined using the original row text.
- Code: eight such blocks from the sanitized MBPP test reference solutions, in task ID order, separated by blank lines. Code serves as text and is never executed.
- Spanish and Simplified Chinese: eight such blocks each from FLORES-200 devtest, in the release order, one sentence per line. Each of the four corpora scores the second half of each block as the next tokens. Positions start with 128 tokens of context, with no BOS or carry-over.
- Use all vocabulary logits. Per corpus report perplexity, KL(A‖B), KL(A‖C), KL(B‖C), KL(C‖B), and top-1 agreement for AB, AC and BC. Report B/A, C/A and C/B perplexity ratios and changes in agreement with A and KL from A.
- ARC-Easy test: sample 300 without replacement from rows sorted by ID. Present the question and its options in source order, relabeling to A through E as needed. Zero-shot prediction is the highest-logit allowed space-prefixed letter directly following `Answer:`. Report correctness, all three paired differences and B/C disagreement.
- Use paired percentile bootstrap 95% intervals with 10,000 draws, resampling complete blocks within each text corpus and questions for ARC. The intervals describe sample variation under this resampling procedure. Top-1 ties use the first maximum.
- Use the 20 prompts in prompts.json with the standard Qwen system message and ChatML markers. Generate greedily to end-of-generation or 96 new tokens. Report every output and cap hit. Count differences by visible text and by token IDs. Flag a clear quality change only where correctness, instruction following, or intelligibility materially changes. Review is qualitative and unblinded.
- Use seed 20261227 (NumPy PCG64). No pass threshold. WebLLM is outside the primary comparison and is skipped.

A tokenizer-only preflight found that bare answer letters merge with the colon in Qwen BPE. Before any inference, the continuation was changed to a space followed by the letter and checked as a single token.
