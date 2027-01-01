#!/bin/sh
# Wish A proof: @primitive8/pulse/ai-sdk. LOCKED: never edit (see AGENTS.md).
#
#   tests/locked/pulse-ai-sdk/run.sh            prints "metric=<passed>/<total> equivalence=PASS|FAIL", exit 0 only if all pass
#   tests/locked/pulse-ai-sdk/run.sh --record   writes baseline.json from the current package (done once, before the lock)
#
# It builds and packs @primitive8/pulse, installs the tarball next to the pinned AI SDK in a temporary project (as a user
# would), then runs:
#   1. checks.mjs     the provider against the real `ai` package, with a fake Pulse model (no GPU)
#   2. tsc            user code type-checks
#   3. browser.mjs    a production Vite build in a real WebGPU Chromium, including useChat with no server
#   4. browser.mjs    equivalence: ordinary ai.generate() output is what the package gave before this wish (baseline.json)
# Measurement notes: TTFT and tok/s are not measured here. Ordinary-generation speed is in bench/pulse-json/.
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

WORK=$(mktemp -d "${TMPDIR:-/tmp}/pulse-ai-sdk-proof.XXXXXX")
HOLD=0
cleanup() {
  [ "$HOLD" = 1 ] && { rm -f /tmp/plasma-heavy.lock/owner; rmdir /tmp/plasma-heavy.lock 2>/dev/null || true; }
  rm -rf "$WORK"
}
trap cleanup EXIT
trap 'exit 130' INT TERM

(cd "$ROOT" && PULSE_DATA="$DATA" scripts/build-packages.sh > "$WORK/build.log" 2>&1) || { tail -20 "$WORK/build.log"; exit 2; }
VERSION=$(cd "$ROOT" && node -p "require('./packages/pulse/package.json').version")
cp "$HERE"/package.json "$HERE"/package-lock.json "$HERE"/checks.mjs "$HERE"/types.ts "$HERE"/app.html "$HERE"/app.tsx "$HERE"/eq.html "$HERE"/eq.ts "$HERE"/serve.ts "$HERE"/vite.config.mjs "$WORK/"
(cd "$WORK" && npm ci --no-audit --no-fund --prefer-offline > "$WORK/npm.log" 2>&1) || { tail -20 "$WORK/npm.log"; exit 2; }
mkdir -p "$WORK/node_modules/@primitive8/pulse"
tar -xzf "$ROOT/build/packages/primitive8-pulse-$VERSION.tgz" --strip-components=1 -C "$WORK/node_modules/@primitive8/pulse"

RESULTS=$WORK/results.jsonl
: > "$RESULTS"
if [ "$RECORD" = 0 ]; then
  echo "== provider checks (fake engine)"
  (cd "$WORK" && node checks.mjs "$RESULTS") || true
  echo "== types"
  if (cd "$WORK" && npx tsc --noEmit --strict --skipLibCheck --target es2022 --module esnext --moduleResolution bundler --jsx react-jsx --lib dom,es2022,dom.asynciterable,dom.iterable types.ts app.tsx > "$WORK/tsc.log" 2>&1); then
    echo "ok   types: user code type-checks"; echo '{"name":"types","ok":true}' >> "$RESULTS"
  else echo "FAIL types: user code type-checks"; head -8 "$WORK/tsc.log"; echo '{"name":"types","ok":false}' >> "$RESULTS"; fi
fi

echo "== production builds"
(cd "$WORK" && ENTRY=eq npx vite build > "$WORK/vite-eq.log" 2>&1) || { echo "equivalence page did not build"; tail -15 "$WORK/vite-eq.log"; }
[ "$RECORD" = 1 ] || (cd "$WORK" && ENTRY=app npx vite build > "$WORK/vite-app.log" 2>&1) || { echo "app did not build:"; grep -m3 -i "error\|missing\|not exported" "$WORK/vite-app.log" || tail -5 "$WORK/vite-app.log"; }

echo "== browser"
until mkdir /tmp/plasma-heavy.lock 2>/dev/null; do sleep 5; done
HOLD=1
printf 'pulse-ai-sdk-proof %s\n' "$$" > /tmp/plasma-heavy.lock/owner
MODE=check; [ "$RECORD" = 1 ] && MODE=record
rc=0
node "$HERE/browser.mjs" "$WORK" "$MODEL" "$HERE/baseline.json" "$RESULTS" "$MODE" || rc=$?
rm -f /tmp/plasma-heavy.lock/owner; rmdir /tmp/plasma-heavy.lock; HOLD=0
[ "$RECORD" = 1 ] && exit $rc
node "$HERE/score.mjs" "$RESULTS" "$HERE/names.json"
