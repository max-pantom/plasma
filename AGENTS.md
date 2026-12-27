## Component names

Max confirmed and locked these names on 2026-12-27. Use these exact names in code, docs, folder names and commit messages. Existing package names (`plasma-tok`, `plasma-tok-wasm`) stay unchanged.

| Name | Role |
|---|---|
| **Plasma** | The full Blood AI stack |
| **Cell** | Tokenizer (step 1, merged) |
| **Pulse** | Browser inference engine (step 2) |
| **Vein** | GPU / WebGPU compute layer (step 2) |
| **Capillary** | Thin JS WebGPU bridge (step 2) |
| **Stem** | Tiny from-scratch model (step 3) |
| **Infusion** | LoRA fine-tuning (step 4) |

## Wish programming
- For a performance, reliability, deletion, or quality goal, use `/wish <rough ask>`, `$wish <rough ask>`, or `wish: <rough ask>` (skill: `.agents/skills/wish/SKILL.md` or `.claude/skills/wish/SKILL.md`). It measures first, shows a wish card, respects `.wish.json`, and waits for Accept before changing code.
- Once a wish is accepted, everything under `bench/` and `tests/locked/` is **read-only for agents**. Never edit, delete, rename or skip those files. Only a human may change them, by adding `wish-lock: approved` to the commit message or PR.
- Never make a number pass by special-casing test inputs, shrinking the workload, or weakening a check. If the proof looks wrong, stop and report it.
