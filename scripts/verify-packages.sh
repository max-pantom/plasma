#!/bin/sh
# Verifies the npm packages the way a user gets them: builds and packs them, installs the tarballs into a clean Vite project
# in a temporary folder outside this repository, runs a production build, type-checks, runs the Cell tests in Node against the
# installed package, and drives the built app in a real WebGPU Chromium (main thread and Web Worker): load, generate, chat, abort.
# Nothing is published. Needs: everything scripts/build-packages.sh needs, network access (npm, and the Cell vocabularies),
# Playwright's playwright-core and Chrome as set up for bench/step2 (PLAYWRIGHT_CORE, PLASMA_CHROME override), and a local copy of
# the model (PULSE_MODEL, default data/models/qwen2.5-0.5b-instruct-q4_0.gguf under PULSE_DATA or ~/Desktop/code/plasma/data).
# The GPU is shared: the browser steps hold the same lock directory as tests/unit/pulse/run.sh.
set -eu
cd "$(dirname "$0")/.."
ROOT=$PWD
DATA=${PULSE_DATA:-$HOME/Desktop/code/plasma/data}
MODEL=${PULSE_MODEL:-$DATA/models/qwen2.5-0.5b-instruct-q4_0.gguf}
[ -f "$MODEL" ] || { echo "verify-packages: model file not found: $MODEL (set PULSE_MODEL)" >&2; exit 2; }
if [ -z "${PLAYWRIGHT_CORE:-}" ]; then
  for cand in "$ROOT/bench/step2/node_modules/playwright-core/index.mjs" "$HOME/Desktop/code/plasma/bench/step2/node_modules/playwright-core/index.mjs"; do
    [ -f "$cand" ] && { PLAYWRIGHT_CORE=$cand; break; }
  done
fi
[ -n "${PLAYWRIGHT_CORE:-}" ] || { echo "verify-packages: playwright-core not found (cd bench/step2 && npm ci, or set PLAYWRIGHT_CORE)" >&2; exit 2; }
export PLAYWRIGHT_CORE

# check CMD...: runs a command, prints its (filtered) output, and stops the whole script if it failed.
check() {
  if "$@" > "$WORK/check.out" 2>&1; then rc=0; else rc=$?; fi
  grep -v "favicon\|ERR_ABORTED\|404 (Not Found)" "$WORK/check.out" | tail -"${TAIL:-14}" || true
  [ "$rc" = 0 ] || { echo "FAILED (exit $rc): $*" >&2; exit 1; }
}
step() { printf '\n== %s\n' "$*"; }
version() { node -p "require('./packages/$1/package.json').version"; }
PULSE_V=$(version pulse); CELL_V=$(version cell); CREATE_V=$(version create-pulse)
sha256() { shasum -a 256 "$1" | cut -d' ' -f1; }

step "build and pack, twice, and compare (reproducibility)"
scripts/build-packages.sh | tee /tmp/verify-packages-build.$$ | tail -3
cp build/packages/primitive8-pulse-$PULSE_V.tgz build/packages/first-pulse.tgz.keep
cp build/packages/primitive8-cell-$CELL_V.tgz build/packages/first-cell.tgz.keep
cp build/packages/primitive8-create-pulse-$CREATE_V.tgz build/packages/first-create.tgz.keep
scripts/build-packages.sh >/dev/null
cmp build/packages/primitive8-pulse-$PULSE_V.tgz build/packages/first-pulse.tgz.keep
cmp build/packages/primitive8-cell-$CELL_V.tgz build/packages/first-cell.tgz.keep
cmp build/packages/primitive8-create-pulse-$CREATE_V.tgz build/packages/first-create.tgz.keep
rm -f build/packages/*.keep /tmp/verify-packages-build.$$
echo "second build is byte-identical"
PULSE_TGZ=$ROOT/build/packages/primitive8-pulse-$PULSE_V.tgz
CELL_TGZ=$ROOT/build/packages/primitive8-cell-$CELL_V.tgz
CREATE_TGZ=$ROOT/build/packages/primitive8-create-pulse-$CREATE_V.tgz
echo "pulse:  $(wc -c < "$PULSE_TGZ" | tr -d ' ') bytes packed, $(tar -tzf "$PULSE_TGZ" | wc -l | tr -d ' ') files"
echo "cell:   $(wc -c < "$CELL_TGZ" | tr -d ' ') bytes packed, $(tar -tzf "$CELL_TGZ" | wc -l | tr -d ' ') files"
echo "create: $(wc -c < "$CREATE_TGZ" | tr -d ' ') bytes packed, $(tar -tzf "$CREATE_TGZ" | wc -l | tr -d ' ') files"
tar -tzf "$PULSE_TGZ" | grep -E "LICENSE|NOTICES|README" ; tar -tzf "$CELL_TGZ" | grep -E "LICENSE|NOTICES|README" ; tar -tzf "$CREATE_TGZ" | grep -E "LICENSE|README|bin.js"
node --test packages/pulse/test/hf.test.ts

WORK=$(mktemp -d "${TMPDIR:-/tmp}/pulse-verify.XXXXXX")
PIDS=""
HOLD=0
unlock() { [ "$HOLD" = 1 ] && { rm -f /tmp/plasma-heavy.lock/owner; rmdir /tmp/plasma-heavy.lock 2>/dev/null || true; HOLD=0; }; return 0; }
trap 'for p in $PIDS; do kill "$p" 2>/dev/null || true; done; unlock; echo "temporary project: $WORK"' EXIT
step "a clean Vite project in $WORK"
cp -R examples/vite/. "$WORK/"
(cd "$WORK" && node -e '
  const fs = require("fs"), p = JSON.parse(fs.readFileSync("package.json"));
  p.dependencies["@primitive8/pulse"] = "file:" + process.argv[1];
  p.dependencies["@primitive8/cell"] = "file:" + process.argv[2];
  p.devDependencies.typescript = "^5.6.0";
  fs.writeFileSync("package.json", JSON.stringify(p, null, 2));' "$PULSE_TGZ" "$CELL_TGZ" \
  && npm install --no-audit --no-fund 2>&1 | tail -2)

step "vite build (production)"
(cd "$WORK" && check npx vite build)

step "TypeScript check against the installed types"
mkdir -p "$WORK/types" && cp packages/pulse/test/types.check.ts "$WORK/types/check.ts"
(cd "$WORK" && npx tsc --noEmit --strict --target es2022 --module esnext --moduleResolution bundler --lib dom,es2022,dom.asynciterable types/check.ts && echo "types ok")

step "Cell in Node, against reference ids (tokenizers 1.0.1, tiktoken 0.14.0, and GGUF headers), using the installed package"
mkdir -p "$WORK/celltest" && cp packages/cell/test/cell.test.ts packages/cell/test/gguf.test.ts packages/cell/test/reference-ids.json "$WORK/celltest/"
(cd "$WORK" && CELL_MODULE=@primitive8/cell PLASMA_ROOT="$ROOT" PULSE_MODEL="$MODEL" node --test celltest/cell.test.ts celltest/gguf.test.ts > "$WORK/node-test.out" 2>&1; rc=$?; grep -E "^(ok|not ok)|^# (pass|fail)" "$WORK/node-test.out"; exit $rc)

step "without the AI SDK nothing extra is installed"
[ ! -e "$WORK/node_modules/ai" ] && [ ! -e "$WORK/node_modules/@ai-sdk" ] && echo "no ai, no @ai-sdk"

step "the AI SDK entry, in a fresh project with ai installed"
mkdir -p "$WORK/aisdk/src" && cp packages/pulse/test/ai-sdk.check.ts "$WORK/aisdk/src/main.ts"
printf '<!doctype html><script type="module" src="./src/main.ts"></script>\n' > "$WORK/aisdk/index.html"
printf '{ "name": "aisdk-check", "private": true, "type": "module" }\n' > "$WORK/aisdk/package.json"
(cd "$WORK/aisdk" && check npm install --no-audit --no-fund "$PULSE_TGZ" ai@^7 @ai-sdk/provider@^4 typescript@^5.9 vite@^6)
(cd "$WORK/aisdk" && check npx tsc --noEmit --strict --skipLibCheck --target es2022 --module esnext --moduleResolution bundler --lib dom,es2022,dom.asynciterable src/main.ts)
(cd "$WORK/aisdk" && check npx vite build)
(cd "$WORK/aisdk" && check node --input-type=module -e '
  import { generateText } from "ai";
  import { pulse } from "@primitive8/pulse/ai-sdk";
  const error = await generateText({ model: pulse(), prompt: "hi", maxRetries: 0 }).then(() => null, (e) => e);
  if (!/WebGPU/.test(error?.message)) throw new Error("expected a WebGPU error on a server, got " + error?.message);
  console.log("on a server: " + error.message);')

step "browser: the built app, and the installed package imported without a bundler"
node packages/pulse/test/serve.ts "$WORK/dist" "$MODEL" 0 > "$WORK/serve-dist.log" &
PIDS="$PIDS $!"
node packages/pulse/test/serve.ts "$WORK" "$MODEL" 0 > "$WORK/serve-root.log" &
PIDS="$PIDS $!"
sleep 1
DIST=$(cat "$WORK/serve-dist.log"); ROOTURL=$(cat "$WORK/serve-root.log")
until mkdir /tmp/plasma-heavy.lock 2>/dev/null; do sleep 5; done
HOLD=1
printf 'verify-packages %s\n' "$$" > /tmp/plasma-heavy.lock/owner
for q in "" "worker=1&"; do
  echo "-- app, ${q:-main thread}"
  check node packages/pulse/test/browser.ts "$DIST/?${q}model=$DIST/model.gguf" --prompt "My name is Zed. Say hello to me by name." --expect zed \
    --followup "What is my name?" --followup-expect zed --reload
done
echo "-- app, abort a long answer"
TAIL=3 check node packages/pulse/test/browser.ts "$DIST/?model=$DIST/model.gguf" --stop --prompt "Write a long story about a dragon who learns to code."
for w in "" "--worker"; do
  echo "-- API checks on the installed package ${w:-(main thread)}"
  TAIL=40 check node packages/pulse/test/api.browser.ts "$ROOTURL" /node_modules/@primitive8/pulse/dist/index.js "$ROOTURL/model.gguf" --page /package.json $w
done
echo "-- React hooks on the installed package"
mkdir -p "$WORK/hooks/src" && cp examples/vite/index.html "$WORK/hooks/" && cp packages/pulse/test/react.fixture.tsx "$WORK/hooks/src/main.tsx"
(cd "$WORK" && npx vite build hooks --config vite.config.ts >/dev/null 2>&1)
node packages/pulse/test/serve.ts "$WORK/hooks/dist" "$MODEL" 0 > "$WORK/serve-hooks.log" &
PIDS="$PIDS $!"
sleep 1
check node packages/pulse/test/react.browser.ts "$(cat "$WORK/serve-hooks.log")"
echo "-- Cell in the browser (installed package)"
cp examples/html/cell.html "$WORK/cell.html"
sed -i.bak 's#../../packages/cell/dist/index.js#/node_modules/@primitive8/cell/dist/index.js#' "$WORK/cell.html" && rm -f "$WORK/cell.html.bak"
TAIL=8 check node packages/cell/test/browser.ts "$ROOTURL/cell.html"
unlock

step "ALL CHECKS PASSED"
