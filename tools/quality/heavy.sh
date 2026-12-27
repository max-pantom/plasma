#!/bin/sh
set -eu
lock=/tmp/plasma-heavy.lock
until mkdir "$lock" 2>/dev/null; do sleep 3; done
trap 'rm -f "$lock/owner"; rmdir "$lock"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
printf 'quality %s\n' "$$" > "$lock/owner"
"$@"
