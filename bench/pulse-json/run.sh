#!/bin/sh
# Proof for the pulse-json wish: ordinary generation (no schema) keeps the same tokens and the same speed. LOCKED.
#   bench/pulse-json/run.sh            prints "metric=decode:<ratio>,ttft:<ratio> equivalence=PASS|FAIL"
#   bench/pulse-json/run.sh --record   writes baseline.json (token ids of the engine at BASE), before the lock
# The engine of commit BASE (Wish A's final commit) is rebuilt from git and timed alternately with the working copy, in
# one browser session, so both feel the same load. Ratios are new speed / old speed (1.00 = same, higher is faster),
# median of the per-round ratios over 21 rounds. PASS needs both >= 0.97 and identical token ids.
# Measurement notes: decode tok/s on this machine varies by about 13% between runs, so never compare separate runs.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
BASE=0a5dcd9c716d8736239176201b2a36727815fd8e
MODE=check; [ "${1:-}" = "--record" ] && MODE=record
DATA=${PULSE_DATA:-$HOME/Desktop/code/plasma/data}
MODEL=${PULSE_MODEL:-$DATA/models/qwen2.5-0.5b-instruct-q4_0.gguf}
[ -f "$MODEL" ] || { echo "model file not found: $MODEL" >&2; exit 2; }
PLAYWRIGHT_CORE=${PLAYWRIGHT_CORE:-$HOME/Desktop/code/plasma/bench/step2/node_modules/playwright-core/index.mjs}
export PLAYWRIGHT_CORE
WORK=$(mktemp -d "${TMPDIR:-/tmp}/pulse-json-bench.XXXXXX")
HOLD=0
cleanup() {
  [ "$HOLD" = 1 ] && { rm -f /tmp/plasma-heavy.lock/owner; rmdir /tmp/plasma-heavy.lock 2>/dev/null || true; }
  rm -rf "$WORK"
}
trap cleanup EXIT
trap 'exit 130' INT TERM
cd "$ROOT"
PULSE_DATA="$DATA" scripts/build-packages.sh --no-pack > "$WORK/build.log" 2>&1 || { tail -20 "$WORK/build.log"; exit 2; }
mkdir -p "$WORK/old" "$WORK/new"
git archive "$BASE" pulse-wasm/js vein/js vein/kernels | tar -x -C "$WORK/old"
cp -R pulse-wasm vein "$WORK/new/" 2>/dev/null
cp build/packages/wasm/pulse.wasm "$WORK/pulse.wasm"
cp packages/pulse/dist/qwen2.5.tokenizer.json "$WORK/tokenizer.json"
node --input-type=module -e '
  import { readdirSync, readFileSync, writeFileSync } from "node:fs";
  import { join } from "node:path";
  const [root, work] = process.argv.slice(1);
  const { toJs } = await import(join(root, "scripts/build-ts.ts"));
  for (const side of ["old", "new"]) for (const dir of ["pulse-wasm/js", "vein/js"]) for (const name of readdirSync(join(work, side, dir))) {
    if (name.endsWith(".ts")) writeFileSync(join(work, side, dir, name.replace(/\.ts$/, ".js")), toJs(join(work, side, dir, name)));
  }' "$ROOT" "$WORK"
cp "$HERE/page.js" "$WORK/page.js"
echo '<!doctype html><meta charset="utf-8"><title>bench</title><script type="module" src="./page.js"></script>' > "$WORK/index.html"
until mkdir /tmp/plasma-heavy.lock 2>/dev/null; do sleep 5; done
HOLD=1
printf 'pulse-json-bench %s\n' "$$" > /tmp/plasma-heavy.lock/owner
rc=0
node "$HERE/run.mjs" "$WORK" "$MODEL" "$HERE/baseline.json" "$MODE" "$ROOT/tests/locked/pulse-json/serve.ts" || rc=$?
exit $rc
