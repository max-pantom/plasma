# Wish: pulse-llama (Pulse runs SmolLM2 135M and 360M Instruct)

Accepted by the owner. Skill version: 0.3.0.
Lock commit: `b5acc9b4663d94c962118cc04cb37984ddb97858` (first lock, tokenizer part: `67030ff1bef21721a06315fdffc83cff509fce7c`). Entry point: `tests/locked/pulse-llama/run.sh`.

## Card
- Goal: SmolLM2 135M and 360M Instruct (Q4_0 GGUF) load, chat and give correct answers in Pulse.
- Now: 0 of 2. Target: 1 of 2, then 2 of 2.
- Proof: 20 prompts per model (13 dev, 7 held out), greedy tokens and first-position logits against a key computed
  without Pulse; token ids match Hugging Face `tokenizers`; Qwen2.5 0.5B output identical to main and at most 5% slower;
  existing tests pass. Limits: `tests/locked/step2/tolerance.json`, unchanged.
- Budget: 1 hour of build time or 20 tries.

## Baseline (unmodified 85df8070, two runs)
0/2 ("unsupported architecture llama"), Qwen identical, time ratio 0.980 and 1.012. Tokenizer 0/1122 cases.
A deliberate fault in the Qwen logits made equivalence FAIL on all 20 cases; faults in tokens, logits and template gave 0/2.

## Measurement notes
- Speed is compared only as a pair in one run (shared Mac).
- The lock was made in two commits: the tokenizer part before any change, the generation part once the model files
  had arrived. Tries 1 and 2 were already committed by then. The generation part was proven on the unmodified base.
- "Correct" means matching the reference model. SmolLM2 itself gets some arithmetic wrong.

## Result: hit
2/2, held-out 7/7 on both, equivalence PASS: after try 2 and again from a deleted build.
