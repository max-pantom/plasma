#!/bin/sh
# Wish pulse-llama: Pulse runs SmolLM2 135M and 360M Instruct (llama, Q4_0) correctly. LOCKED: never edit (see AGENTS.md).
# Prints one summary line "metric=<models passing>/2 ... equivalence=PASS|FAIL" and exits non-zero unless both pass.
#
#   tests/locked/pulse-llama/run.sh             the whole proof
#   tests/locked/pulse-llama/run.sh --browser   the browser checks only (no existing tests, no tokenizer part)
#
# The key (golden/) is computed without Pulse: token ids by Hugging Face `tokenizers`, answers and logits by exact.py
# (NumPy F32), cross-checked with llama.cpp (make_key.py). Limits: ../step2/tolerance.json, unchanged.
# Equivalence: Qwen2.5 0.5B Q4_0 gives bit-identical ids and logits to the unmodified engine of commit BASE, built here,
# and the paired median time (same page, alternating order) is at most 1.05x.
# Measurement notes: speed is only compared as a pair in one run, because this Mac is shared and timings drift.
# Needs: Blood, node 22, npm ci in the repo root and bench/step2, the Playwright Chromium of step 2, and the GGUF files.
set -eu
cd "$(dirname "$0")/../../.."
BASE=85df8070f353661528951bcecf3c5631879eb27b
. scripts/env.sh
[ -d bench/step2/node_modules/playwright-core ] || { echo "metric=0/2 equivalence=FAIL error=run-npm-ci-in-bench/step2"; exit 1; }
ONLY_BROWSER=0
[ "${1:-}" = "--browser" ] && { ONLY_BROWSER=1; shift; }
W=build/pulse-llama
mkdir -p "$W"
fail() { echo "metric=0/2 equivalence=FAIL error=$1"; exit 1; }

sh bench/step2/build-wasm.sh >"$W/build.log" 2>&1 || { tail -20 "$W/build.log"; fail build; }
node scripts/build-ts.ts >/dev/null || fail build-ts

# the unmodified engine, from git
rm -rf "$W/base" "$W/base.wasm"
mkdir -p "$W/base"
git archive "$BASE" workspace.blood package.lock pulse pulse-text pulse-wasm vein plasma-tok plasma-tok-wasm plasma-tok-cli examples/blood scripts/build-ts.ts |
    tar -x -C "$W/base"
(cd "$W/base" && blood build pulse_wasm --target wasm32-unknown-unknown --emit cdylib --opt 3 --lto full -o ../base.wasm &&
    node scripts/build-ts.ts) >"$W/base.log" 2>&1 || { tail -20 "$W/base.log"; fail base-build; }

existing=0
if [ "$ONLY_BROWSER" = 0 ]; then
    for package in pulse pulse_text plasma_tok vein; do
        blood test "$package" >"$W/test-$package.log" 2>&1 || { tail -20 "$W/test-$package.log"; existing=1; }
    done
    npm test >"$W/test-npm.log" 2>&1 || { tail -30 "$W/test-npm.log"; existing=1; }
    npm run typecheck >"$W/test-types.log" 2>&1 || { tail -30 "$W/test-types.log"; existing=1; }
    sh tests/locked/step2/run.sh >"$W/test-step2.log" 2>&1 || existing=1 # takes and releases the GPU lock itself
    tail -1 "$W/test-step2.log"
    sh tests/locked/pulse-llama/tokenizer.sh >"$W/test-tokenizer.log" 2>&1 || existing=1
    tail -1 "$W/test-tokenizer.log"
    [ "$existing" = 0 ] && echo "existing tests and tokenizer: PASS" || echo "existing tests or tokenizer: FAIL (see $W/test-*.log)"
fi

. bench/step2/heavy-lock.sh
heavy_lock
rc=0
node tests/locked/pulse-llama/run.mjs "$@" || rc=$?
[ "$existing" = 0 ] || rc=1
exit $rc
