#!/bin/sh
# Proves the checks can fail: the real engine and a well-behaved stand-in pass, every faulty engine is caught.
# Runs three browsers at once (no timings are judged) under one machine lock.
set -u
cd "$(dirname "$0")/../.."
[ -d bench/step2/node_modules/playwright-core ] || { echo "selftest=FAIL (run bench/pulse-kv/run.sh once first)"; exit 1; }
. bench/step2/heavy-lock.sh
heavy_lock
sh bench/step2/build-wasm.sh >&2 || exit 1
export OUT=build/pulse-kv/selftest
rm -rf "$OUT"; mkdir -p "$OUT"
# name part engine-mode expectation
cat > "$OUT/rows" <<ROWS
real-engine equivalence - pass
stand-in equivalence sim pass
stand-in-features features sim all
stale-cache equivalence stale fail
one-token-short equivalence short fail
lies-about-reuse equivalence lies fail
writes-when-off equivalence writes fail
hardcoded equivalence hardcoded fail
trusts-damaged features corrupt miss:corrupt-entry-ignored,truncated-entry-ignored
ignores-identity features mixed miss:other-model-not-used,other-tied-not-used
ROWS
xargs -P 3 -L 1 sh -c '
    engine=/repo/pulse-wasm/js/pulse.js
    [ "$2" = - ] || engine="/repo/bench/pulse-kv/faulty.js?mode=$2"
    node bench/pulse-kv/run.mjs --only "$1" --engine "$engine" --report "$OUT/$0.json" > "$OUT/$0.log" 2>&1
    echo $? > "$OUT/$0.code"
' < "$OUT/rows"
bad=0
while read -r name part mode want; do
    line=$(grep '^metric=' "$OUT/$name.log" | tail -1)
    code=$(cat "$OUT/$name.code")
    missed=$(sed -n 's/^missed: //p' "$OUT/$name.log")
    ok=no
    case "$line" in *error=incomplete*|"") ;; *)
        case "$want" in
            pass) [ "$code" = 0 ] && ok=yes ;;
            fail) [ "$code" != 0 ] && ok=yes ;;
            all) [ "$code" = 0 ] && [ -z "$missed" ] && ok=yes ;;
            miss:*) [ "$missed" = "${want#miss:}" ] && ok=yes ;;
        esac ;;
    esac
    [ "$ok" = yes ] && verdict=ok || { verdict=UNEXPECTED; bad=1; }
    printf '%-10s %-18s want=%-4s %s%s\n' "$verdict" "$name" "${want%%:*}" \
        "$(echo "$line" | grep -oE '(equivalence|features|violations|cases|heldout)=[^ ]+' | tr '\n' ' ')" "${missed:+missed=$missed}"
done < "$OUT/rows"
if node bench/pulse-kv/run.mjs --engine /repo/does-not-exist.js 2>/dev/null | grep -q 'error=incomplete'; then
    echo "ok         missing-engine     incomplete run fails"
else echo "UNEXPECTED missing-engine"; bad=1; fi
[ "$bad" = 0 ] && echo "selftest=PASS" || echo "selftest=FAIL"
exit "$bad"
