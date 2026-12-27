#!/bin/sh
set -eu
cd "$(dirname "$0")/../../.."
until mkdir /tmp/plasma-heavy.lock 2>/dev/null; do sleep 5; done
trap 'unlink /tmp/plasma-heavy.lock/owner; rmdir /tmp/plasma-heavy.lock' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
printf 'integration %s\n' "$$" > /tmp/plasma-heavy.lock/owner
if [ "${1:-}" = --reference ]; then
    integration_data=${PULSE_DATA:-"$HOME/Desktop/code/plasma/data"}
    python3 tests/unit/pulse/reference.py "${PULSE_MODEL:-"$integration_data/models/qwen2.5-0.5b-instruct-q4_0.gguf"}"
else
    node tests/unit/pulse/run.mjs "$@"
fi
