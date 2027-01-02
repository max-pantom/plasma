#!/bin/sh
# Wish B proof: JSON that always matches a JSON Schema. LOCKED: never edit (see AGENTS.md).
#
#   tests/locked/pulse-json/run.sh            prints "metric=<passed>/<total> equivalence=PASS|FAIL", exit 0 only if all pass
#   tests/locked/pulse-json/run.sh --record   writes baseline.json from the current package (done once, before the lock)
#
# It builds and packs @primitive8/pulse, installs the tarball next to the pinned AI SDK and ajv (the independent judge;
# the implementation may not use it) in a temporary project, then runs:
#   1. checks.mjs   the schema matcher: 10,000 random runs (3,000 on held-back schemas), valid and broken values,
#                   refused schemas; and the AI SDK mapping with a fake model. No GPU.
#   2. tsc          user code type-checks
#   3. size.mjs     the card's size limits
#   4. browser.mjs  the real model: 32 card prompts and 12 held-back ones, truncation, streaming, sampling, Web Worker,
#                   AI SDK structured output; and ordinary generate() output equals baseline.json.
# Token ids and speed of ordinary generation are in bench/pulse-json/.
# Measurement notes: "now" for the card was 19/32 valid with the schema written into the prompt, greedy, by hand.
# Valid does not mean correct. Decode speed on this machine varies by about 13% between runs.
# Needs: Blood and node (scripts/setup.sh), the npm registry or cache, Playwright as set up for bench/step2
# (PLAYWRIGHT_CORE, PLASMA_CHROME override) and the local model (PULSE_MODEL). The GPU part holds /tmp/plasma-heavy.lock.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../.." && pwd)
RECORD=0; [ "${1:-}" = "--record" ] && RECORD=1
DATA=${PULSE_DATA:-$HOME/Desktop/code/plasma/data}
MODEL=${PULSE_MODEL:-$DATA/models/qwen2.5-0.5b-instruct-q4_0.gguf}
[ -f "$MODEL" ] || { echo "model file not found: $MODEL (set PULSE_MODEL)" >&2; exit 2; }
PLAYWRIGHT_CORE=${PLAYWRIGHT_CORE:-$HOME/Desktop/code/plasma/bench/step2/node_modules/playwright-core/index.mjs}
[ -f "$PLAYWRIGHT_CORE" ] || { echo "playwright-core not found (set PLAYWRIGHT_CORE)" >&2; exit 2; }
export PLAYWRIGHT_CORE

WORK=$(mktemp -d "${TMPDIR:-/tmp}/pulse-json-proof.XXXXXX")
HOLD=0
cleanup() {
  [ "$HOLD" = 1 ] && { rm -f /tmp/plasma-heavy.lock/owner; rmdir /tmp/plasma-heavy.lock 2>/dev/null || true; }
  rm -rf "$WORK"
}
trap cleanup EXIT
trap 'exit 130' INT TERM

(cd "$ROOT" && PULSE_DATA="$DATA" scripts/build-packages.sh > "$WORK/build.log" 2>&1) || { tail -20 "$WORK/build.log"; exit 2; }
VERSION=$(cd "$ROOT" && node -p "require('./packages/pulse/package.json').version")
cp "$HERE"/package.json "$HERE"/package-lock.json "$HERE"/checks.mjs "$HERE"/dev.mjs "$HERE"/heldback.mjs "$HERE"/coverage.mjs "$HERE"/types.ts "$HERE"/app.html "$HERE"/app.ts "$HERE"/eq.html "$HERE"/eq.ts "$HERE"/serve.ts "$HERE"/vite.config.mjs "$WORK/"
(cd "$WORK" && npm ci --no-audit --no-fund --prefer-offline > "$WORK/npm.log" 2>&1) || { tail -20 "$WORK/npm.log"; exit 2; }
mkdir -p "$WORK/node_modules/@primitive8/pulse"
tar -xzf "$ROOT/build/packages/primitive8-pulse-$VERSION.tgz" --strip-components=1 -C "$WORK/node_modules/@primitive8/pulse"

RESULTS=$WORK/results.jsonl
: > "$RESULTS"
if [ "$RECORD" = 0 ]; then
  echo "== matcher and AI SDK checks (no GPU)"
  (cd "$WORK" && node checks.mjs "$RESULTS") || true
  echo "== types"
  if (cd "$WORK" && npx tsc --noEmit --strict --skipLibCheck --target es2022 --module esnext --moduleResolution bundler --lib dom,es2022,dom.asynciterable,dom.iterable types.ts > "$WORK/tsc.log" 2>&1); then
    echo "ok   types: user code type-checks"; echo '{"name":"types","ok":true}' >> "$RESULTS"
  else echo "FAIL types: user code type-checks"; head -8 "$WORK/tsc.log"; echo '{"name":"types","ok":false}' >> "$RESULTS"; fi
fi
[ "$RECORD" = 1 ] || node "$HERE/size.mjs" "$WORK/node_modules/@primitive8/pulse" "$ROOT/build/packages/primitive8-pulse-$VERSION.tgz" "$RESULTS"

echo "== production builds"
(cd "$WORK" && ENTRY=eq npx vite build > "$WORK/vite-eq.log" 2>&1) || { echo "equivalence page did not build"; tail -15 "$WORK/vite-eq.log"; }
[ "$RECORD" = 1 ] || (cd "$WORK" && ENTRY=app npx vite build > "$WORK/vite-app.log" 2>&1) || { echo "app did not build:"; grep -m3 -i "error\|missing\|not exported" "$WORK/vite-app.log" || tail -5 "$WORK/vite-app.log"; }

echo "== browser"
until mkdir /tmp/plasma-heavy.lock 2>/dev/null; do sleep 5; done
HOLD=1
printf 'pulse-json-proof %s\n' "$$" > /tmp/plasma-heavy.lock/owner
MODE=check; [ "$RECORD" = 1 ] && MODE=record
rc=0
node "$HERE/browser.mjs" "$WORK" "$MODEL" "$HERE/baseline.json" "$RESULTS" "$MODE" || rc=$?
rm -f /tmp/plasma-heavy.lock/owner; rmdir /tmp/plasma-heavy.lock; HOLD=0
[ "$RECORD" = 1 ] && exit $rc
node "$HERE/score.mjs" "$RESULTS" "$HERE/names.json"
