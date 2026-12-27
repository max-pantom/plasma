#!/bin/sh
set -eu
cd "$(dirname "$0")/../../.."
if [ "${1:-}" != --reference ]; then
    for arg in "$@"; do
        if [ "$arg" = --full ] && [ ! -f build/pulse-reference/cases.json ]; then
            echo "pulse tests: --full requires build/pulse-reference (missing build/pulse-reference/cases.json)." >&2
            echo "Generate it by building build/pulse (. scripts/env.sh && blood build pulse.main --opt 3 -o build/pulse) and running: tests/unit/pulse/run.sh --reference" >&2
            exit 1
        fi
    done
fi
until mkdir /tmp/plasma-heavy.lock 2>/dev/null; do sleep 5; done
trap 'unlink /tmp/plasma-heavy.lock/owner; rmdir /tmp/plasma-heavy.lock' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
printf 'integration %s\n' "$$" > /tmp/plasma-heavy.lock/owner
if [ "${1:-}" = --reference ]; then
    integration_data=${PULSE_DATA:-"$HOME/Desktop/code/plasma/data"}
    python3 tests/unit/pulse/reference.py "${PULSE_MODEL:-"$integration_data/models/qwen2.5-0.5b-instruct-q4_0.gguf"}"
else
    if ! scripts/deploy-pulse-demo.sh --build-only; then
        echo "pulse tests: engine build failed (scripts/deploy-pulse-demo.sh --build-only)" >&2
        exit 1
    fi
    node tests/unit/pulse/run.mjs "$@"
fi
