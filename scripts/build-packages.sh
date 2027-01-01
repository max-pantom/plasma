#!/bin/sh
# Builds the two npm packages (@primitive8/pulse and @primitive8/cell) from the sources in this repository.
#   scripts/build-packages.sh              builds both WebAssembly modules, assembles packages/*/dist, packs tarballs into build/packages
#   scripts/build-packages.sh --no-pack    stops after packages/*/dist
# The output is reproducible: Blood's builds are deterministic and npm pack writes fixed timestamps, so a second run
# prints the same SHA-256 for each tarball. Nothing is published or uploaded.
# Needs: Blood 0.0.23 and wasm-ld (scripts/setup.sh), node 22.18+ (it runs the TypeScript build script), npm, curl (only when data/vocab/qwen2.5.tokenizer.json is missing).
set -eu
PACK=1
case "${1:-}" in
  "") ;;
  --no-pack) PACK=0 ;;
  *) echo "build-packages: unknown argument: $1 (expected --no-pack)" >&2; exit 2 ;;
esac
cd "$(dirname "$0")/.."
. scripts/env.sh

QWEN_SHA=c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539
QWEN_URL=https://huggingface.co/Qwen/Qwen2.5-0.5B/resolve/060db6499f32faf8b98477b0a26969ef7d8b9987/tokenizer.json
sha256() { shasum -a 256 "$1" | cut -d' ' -f1; }

OUT=build/packages
mkdir -p "$OUT/wasm"

# The Qwen 2.5 vocabulary (Apache-2.0): the copy from scripts/setup.sh, or the pinned download. Either way it is checked.
VOCAB=""
for cand in "${PULSE_DATA:-/nonexistent}/vocab/qwen2.5.tokenizer.json" data/vocab/qwen2.5.tokenizer.json; do
  [ -f "$cand" ] && { VOCAB=$cand; break; }
done
if [ -z "$VOCAB" ]; then
  VOCAB="$OUT/qwen2.5.tokenizer.json"
  curl -fsSL -o "$VOCAB" "$QWEN_URL"
fi
[ "$(sha256 "$VOCAB")" = "$QWEN_SHA" ] || { echo "build-packages: $VOCAB does not have the expected SHA-256 $QWEN_SHA" >&2; exit 3; }

blood build pulse_wasm --target wasm32-unknown-unknown --emit cdylib --opt 3 --lto full -o "$OUT/wasm/pulse.wasm"
blood build plasma_tok_wasm --target wasm32-unknown-unknown --emit cdylib --opt 3 --lto full -o "$OUT/wasm/cell.wasm"
test -s "$OUT/wasm/pulse.wasm" && test -s "$OUT/wasm/cell.wasm"

[ -d node_modules/typescript ] || npm ci --no-audit --no-fund
node scripts/build-packages.ts "$OUT/wasm" "$VOCAB"

if [ "$PACK" = "1" ]; then
  rm -f "$OUT"/*.tgz
  for pkg in pulse cell create-pulse; do
    (cd "packages/$pkg" && npm pack --silent --pack-destination "../../$OUT" >/dev/null)
  done
  for f in "$OUT"/*.tgz; do printf '%s  %s bytes  sha256 %s\n' "$f" "$(wc -c < "$f" | tr -d ' ')" "$(sha256 "$f")"; done
fi
