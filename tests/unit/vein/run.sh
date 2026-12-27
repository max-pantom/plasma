#!/bin/sh
set -eu
if [ "${1:-}" = --timing ]; then
    until mkdir /tmp/plasma-heavy.lock 2>/dev/null; do sleep 5; done
    trap 'rm -f /tmp/plasma-heavy.lock/owner; rmdir /tmp/plasma-heavy.lock' EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
    printf 'B %s\n' "$$" > /tmp/plasma-heavy.lock/owner
fi
node "$(dirname "$0")/run.mjs" "$@"
