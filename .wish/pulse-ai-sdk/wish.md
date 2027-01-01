# Wish: pulse-ai-sdk (Pulse works with the Vercel AI SDK)

Accepted by the owner on 2027-01-01. Skill version: 0.3.0.
Lock commit: `c451758c559303d9ed4bf1ae27f189f7724f76c6` (first lock `348f32e`) (`tests/locked/pulse-ai-sdk/`). Entry point: `tests/locked/pulse-ai-sdk/run.sh`.

## Card
- Goal: streamText, generateText and useChat apps run on Pulse in the browser, with no server.
- Now: not possible. Target: all locked checks pass (34).
- Proof: provider checks against the real `ai` 7.1.23 with a fake engine, a type check, a Vite app on the GPU including useChat,
  and equivalence of ordinary `ai.generate()` output (7 cases, greedy and seeded).
- Subpath `@primitive8/pulse/ai-sdk`, optional peer dependency. Budget: 3 hours or 40 tries.

## Baseline (lock, unmodified package)
0/34, equivalence PASS (two runs). Truncating each answer by one character made equivalence FAIL on all 7 cases.

## Lock commit changed
The first proof had a one-line fault (`vite.config.mjs` lacked the automatic JSX transform), found after the first try.
The owner fixed and approved it in `c451758`, which is the lock commit from then on.

## Result: hit
34/34, equivalence PASS: twice from a deleted build on the first provider, and again after turn-taking was added.
Added after the card, on the owner's request: requests for one shared model take turns (`packages/pulse/test/turns.test.ts`).
Main entry: `index.js` + `turns.js` are 833 gzip bytes more than before, over the card's 512 (`index.js` alone: +424).
`ai-sdk.js` 2,400 bytes (limit 3 KB). Packed package +4,548 bytes (limit 25 KB). Engine files unchanged.

## Not in the locked proof
JSON response formats get a warning and plain text until the pulse-json wish. The proof leaves this out on purpose,
because that wish changes it.
