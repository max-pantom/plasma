#!/bin/sh
# Proves the checks can fail: the clean replay mock passes, an accepted near-tie passes,
# and every deliberately wrong output is caught.
set -u
cd "$(dirname "$0")/../../.."
bad=0
check() { # fault want-exit-code
    line=$(node tests/locked/step2/run.mjs --engine "/repo/bench/step2/mock/pulse-mock.js?mode=replay&fault=$1" \
        --report "build/d/selftest-$1.json" | tail -1)
    code=$?
    case "$line" in *correctness=PASS*) got=0 ;; *) got=1 ;; esac
    [ "$got" = "$2" ] && verdict=ok || { verdict=UNEXPECTED; bad=1; }
    printf '%-10s %-13s %s\n' "$verdict" "$1" "$line"
}
for f in none:0 near-tie:0 wrong-token:1 wrong-logits:1 bad-template:1 bad-stream:1 wrong-eos:1 no-abort:1 unseeded:1 heldout-only:1; do
    check "${f%:*}" "${f#*:}"
done
node tests/locked/step2/run.mjs --engine /repo/does-not-exist.js | tail -1 | grep -q 'correctness=FAIL' && echo "ok         missing-engine fails" || bad=1
[ "$bad" = 0 ] && echo "selftest=PASS" || echo "selftest=FAIL"
exit "$bad"
