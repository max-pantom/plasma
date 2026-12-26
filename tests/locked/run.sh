#!/bin/sh
# Runs every locked acceptance test. Needs: data/ (scripts/setup.sh), build/plasma-tok, demo/dist/plasma_tok.wasm.
set -u
cd "$(dirname "$0")/../.."
PY=${PY:-data/venv/bin/python}
rc=0
for t in test_golden.py test_errors.py test_batch_parity.py test_differential.py; do
  echo "=== $t"; "$PY" tests/locked/$t || rc=1
done
echo "=== test_wasm_parity.mjs"; node tests/locked/test_wasm_parity.mjs || rc=1
[ $rc = 0 ] && echo "ALL LOCKED TESTS PASSED" || echo "SOME LOCKED TESTS FAILED"
exit $rc
