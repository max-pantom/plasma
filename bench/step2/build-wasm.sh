#!/bin/sh
# Builds the engine under test from the current sources, with the flags of scripts/deploy-pulse-demo.sh.
# Always rebuilds, so a run can never measure a stale pulse.wasm.
set -eu
cd "$(dirname "$0")/../.."
. scripts/env.sh
mkdir -p build/step2
rm -f build/step2/pulse.wasm
blood build pulse_wasm --target wasm32-unknown-unknown --emit cdylib --opt 3 --lto full -o build/step2/pulse.wasm
test -s build/step2/pulse.wasm
