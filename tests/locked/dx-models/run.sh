#!/bin/sh
# Full browser header checks were ~16x costlier than layout alone, cold 1.22s vs
# warm 441ms for eight. Header coverage is distinct from local numerical parity.
# Build both originals and candidates fresh. Run prepare.sh once beforehand.
set -eu
cd "$(dirname "$0")/../../.."
. scripts/env.sh
export DX_DIR=${DX_DIR:-/tmp/wish-dx-models}
export TMPDIR="$DX_DIR"
mkdir -p "$DX_DIR/base"
git archive 7b27acf7c8266523a2070495c24c99330e962a6a workspace.blood package.lock pulse pulse-text vein pulse-wasm plasma-tok plasma-tok-wasm plasma-tok-cli spikes/spike-1a examples/blood | tar -xf - -C "$DX_DIR/base"
build() { blood build pulse_wasm --target wasm32-unknown-unknown --emit cdylib --opt 3 --lto full -o "$DX_DIR/$1.wasm" >&2; }
(cd "$DX_DIR/base" && build base)
build candidate
node tests/locked/dx-models/run.mjs "$@"
