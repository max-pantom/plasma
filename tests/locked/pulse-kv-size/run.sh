#!/bin/sh
# Locked proof for the pulse-kv-size wish: grow-as-needed KV cache (Step 1) and opt-in f16 KV cache (Step 2).
#   tests/locked/pulse-kv-size/run.sh [--record] [--step1] [--final] [--engine URL|FILE] [--orig-ref SHA] [--quick] [--no-build] [--report FILE]
#
# Prints one machine-readable summary line:
#   metric=kv500_f32_mib:<x> kv500_f16_mib:<y> kv4096_f16_mib:<z> speed_ratio:<r> equivalence=PASS|FAIL features=<p>/<N> dev=<d>/<D> heldout=<h>/<H> violations=<v>
# Exits non-zero on any equivalence failure, violation, crash, or unmet target (with --step1 / --final).
#
# Measurement notes:
#  - Real GPU buffer bytes are measured by instrumenting GPUDevice.prototype.createBuffer / GPUBuffer.prototype.destroy
#    and cross-checked against engine.info().gpuBytes.
#  - KV bytes are computed as (live STORAGE buffer bytes - original engine's fixed non-KV storage bytes).
#  - Speed alternates the original engine (baseline commit 150747c) and the current engine in pairs inside the same
#    Chromium session, both in steady state (500-token prompt + 24 decode tokens) and across fresh growth.
#  - Low Power Mode (pmset -g) and 1-min load average are recorded with every run.
#  - Held-out prompts print only aggregate pass counts (heldout=H/6).
#  - Takes /tmp/plasma-heavy.lock itself with a bounded wait (LOCK_WAIT_SECS, default 600s) and removes only its own lock.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../../.." && pwd)
cd "$ROOT"

ORIG_REF="150747c"
NO_BUILD=0
SKIP_ORIG=0
PASS_ARGS=""
while [ $# -gt 0 ]; do
  case "$1" in
    --orig-ref) ORIG_REF="$2"; shift 2 ;;
    --no-build) NO_BUILD=1; shift ;;
    --no-orig) SKIP_ORIG=1; shift ;;
    --record) SKIP_ORIG=1; PASS_ARGS="$PASS_ARGS --record"; shift ;;
    *) PASS_ARGS="$PASS_ARGS $1"; shift ;;
  esac
done

DATA=${PULSE_DATA:-/Users/mac/Desktop/code/plasma/data}
export PLASMA_MODELS=${PLASMA_MODELS:-$DATA/models}
export PLASMA_VOCAB=${PLASMA_VOCAB:-$DATA/vocab}

if [ ! -d bench/step2/node_modules/playwright-core ]; then
  main_pw=/Users/mac/Desktop/code/plasma/bench/step2/node_modules/playwright-core
  if [ -d "$main_pw" ]; then
    mkdir -p bench/step2/node_modules
    ln -sfn "$main_pw" bench/step2/node_modules/playwright-core
  else
    echo "metric=NA equivalence=FAIL error=incomplete (playwright-core missing)"
    exit 1
  fi
fi

if [ ! -d node_modules/@webgpu/types ]; then
  npm ci --offline --no-audit --no-fund >&2 || {
    echo "metric=NA equivalence=FAIL error=incomplete (node_modules missing)"
    exit 1
  }
fi

# Bounded shared-machine lock (never nests around another script that takes the lock).
LOCK_DIR=/tmp/plasma-heavy.lock
LOCK_WAIT_SECS=${LOCK_WAIT_SECS:-600}
HOLD=0
cleanup() {
  if [ "$HOLD" = 1 ] && [ "$(awk '{print $2}' "$LOCK_DIR/owner" 2>/dev/null || true)" = "$$" ]; then
    rm -f "$LOCK_DIR/owner"
    rmdir "$LOCK_DIR" 2>/dev/null || true
  fi
}
trap cleanup EXIT
trap 'exit 130' INT TERM

waited=0
until mkdir "$LOCK_DIR" 2>/dev/null; do
  owner_pid=$(awk '{print $2}' "$LOCK_DIR/owner" 2>/dev/null || true)
  if [ -n "${owner_pid:-}" ] && ! kill -0 "$owner_pid" 2>/dev/null; then
    rm -rf "$LOCK_DIR" 2>/dev/null || true
    continue
  fi
  if [ "$waited" -ge "$LOCK_WAIT_SECS" ]; then
    echo "metric=NA equivalence=FAIL error=incomplete (timed out waiting ${LOCK_WAIT_SECS}s for $LOCK_DIR)"
    exit 1
  fi
  sleep 5
  waited=$((waited + 5))
done
printf 'pulse-kv-size %s\n' "$$" > "$LOCK_DIR/owner"
HOLD=1

if [ "$NO_BUILD" = 0 ]; then
  sh bench/step2/build-wasm.sh >&2 || { echo "metric=NA equivalence=FAIL error=incomplete (pulse.wasm build failed)"; exit 1; }
  node scripts/build-ts.ts >&2 || { echo "metric=NA equivalence=FAIL error=incomplete (build-ts failed)"; exit 1; }
  PULSE_DATA="$DATA" sh scripts/build-packages.sh --no-pack >&2 || { echo "metric=NA equivalence=FAIL error=incomplete (build-packages failed)"; exit 1; }
fi

ORIG_ARGS=""
if [ "$SKIP_ORIG" = 0 ] && git rev-parse -q --verify "$ORIG_REF^{commit}" >/dev/null 2>&1; then
  ORIG_SHA=$(git rev-parse --short "$ORIG_REF")
  ORIG_DIR="/tmp/wish-kv-size/orig-$ORIG_SHA"
  if [ ! -f "$ORIG_DIR/ready" ]; then
    rm -rf "$ORIG_DIR.tmp"
    mkdir -p "$ORIG_DIR.tmp"
    git archive "$ORIG_REF" | tar -x -C "$ORIG_DIR.tmp"
    mkdir -p "$ORIG_DIR.tmp/node_modules"
    ln -sfn /Users/mac/Desktop/code/plasma/node_modules/typescript "$ORIG_DIR.tmp/node_modules/typescript"
    (cd "$ORIG_DIR.tmp" && sh bench/step2/build-wasm.sh >&2 && node scripts/build-ts.ts >&2) || {
      rm -rf "$ORIG_DIR.tmp"
      echo "metric=NA equivalence=FAIL error=incomplete (orig engine build failed)"
      exit 1
    }
    mkdir -p "$ORIG_DIR/pulse-wasm/js" "$ORIG_DIR/vein/js" "$ORIG_DIR/vein/kernels"
    cp "$ORIG_DIR.tmp/build/step2/pulse.wasm" "$ORIG_DIR/pulse.wasm"
    cp "$ORIG_DIR.tmp/pulse-wasm/js/pulse.js" "$ORIG_DIR.tmp/pulse-wasm/js/kv.js" "$ORIG_DIR/pulse-wasm/js/"
    cp "$ORIG_DIR.tmp/vein/js/capillary.js" "$ORIG_DIR/vein/js/"
    cp "$ORIG_DIR.tmp/vein/kernels"/* "$ORIG_DIR/vein/kernels/"
    rm -rf "$ORIG_DIR.tmp"
    touch "$ORIG_DIR/ready"
  fi
  ORIG_ARGS="--orig-dir $ORIG_DIR"
fi

# shellcheck disable=SC2086
node "$HERE/run.mjs" $ORIG_ARGS $PASS_ARGS
