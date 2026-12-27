#!/bin/bash
set -eu
until mkdir /tmp/plasma-heavy.lock 2>/dev/null; do sleep 5; done
trap 'rm -f /tmp/plasma-heavy.lock/owner; rmdir /tmp/plasma-heavy.lock' EXIT
echo "A $$" >/tmp/plasma-heavy.lock/owner
node "$(dirname "$0")/runner.cjs" "$@"
