# Wish: pulse-ai-sdk (Pulse works with the Vercel AI SDK)

Accepted by the owner on 2027-01-01. Skill version: 0.3.0.
Lock commit: `348f32e37e1a4cbdc6f44a2d8677fb4715efe7da` (`tests/locked/pulse-ai-sdk/`). Entry point: `tests/locked/pulse-ai-sdk/run.sh`.

## Card
- Goal: streamText, generateText and useChat apps run on Pulse in the browser, with no server.
- Now: not possible. Target: all locked checks pass (34).
- Proof: provider checks against the real `ai` 7.1.23 with a fake engine, a type check, a Vite app on the GPU including useChat,
  and equivalence of ordinary `ai.generate()` output (7 cases, greedy and seeded).
- Subpath `@primitive8/pulse/ai-sdk`, optional peer dependency. Budget: 3 hours or 40 tries.

## Baseline (lock, unmodified package)
0/34, equivalence PASS (two runs). Truncating each answer by one character made equivalence FAIL on all 7 cases.

## Status: STOPPED, the locked proof is wrong in one line (needs a human)
`vite.config.mjs` does not set the automatic JSX transform, so the proof's own app.tsx crashes with
`ReferenceError: React is not defined` before Pulse is involved. That fails gpu-usechat, gpu-followup and gpu-no-server.
A copy of the proof outside the repository, with only this line added, scored 34/34 equivalence=PASS.

Fix, for a human to commit with the approval token from AGENTS.md in the message:

```diff
--- a/tests/locked/pulse-ai-sdk/vite.config.mjs
+++ b/tests/locked/pulse-ai-sdk/vite.config.mjs
   base: "./",
+  esbuild: { jsx: "automatic" },
```

## Not in the locked proof
JSON response formats get a warning and plain text until the pulse-json wish. The proof leaves this out on purpose,
because that wish changes it.
