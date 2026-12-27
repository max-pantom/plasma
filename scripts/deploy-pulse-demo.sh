#!/bin/sh
# Assembles demo-pulse/dist and deploys it to the Cloudflare Pages project `plasma-pulse-demo`.
# Credentials come from the environment (CLOUDFLARE_API_TOKEN, CLOUDFLARE_ACCOUNT_ID) or a gitignored `.env.local`.
# Model weights (~429 MB GGUF) are NOT bundled here because Cloudflare Pages has a 25 MB per-file limit;
# the page fetches them cross-origin from Hugging Face and caches them in the browser.
# Use `--build-only` to assemble demo-pulse/dist without deploying.
set -eu
cd "$(dirname "$0")/.."
. scripts/env.sh
PROJECT=plasma-pulse-demo
[ -f .env.local ] && { set -a; . ./.env.local; set +a; }

DIST=demo-pulse/dist
rm -rf "$DIST"
mkdir -p "$DIST/src" "$DIST/vocab"

# Static page assets and mock engine (?mock=1)
cp demo-pulse/index.html demo-pulse/style.css demo-pulse/app.js demo-pulse/cache.js demo-pulse/mock-engine.js "$DIST/"
cp demo-pulse/src/icons.js "$DIST/src/"

# Qwen 2.5 vocabulary (Apache-2.0, ~7 MB, well under Cloudflare Pages' 25 MB limit). Never Llama 3.
VOCAB_SRC=""
for cand in data/vocab/qwen2.5.tokenizer.json /Users/mac/Desktop/code/plasma/data/vocab/qwen2.5.tokenizer.json; do
  if [ -f "$cand" ]; then VOCAB_SRC="$cand"; break; fi
done
if [ -n "$VOCAB_SRC" ]; then
  cp "$VOCAB_SRC" "$DIST/vocab/qwen2.5.tokenizer.json"
else
  echo "deploy-pulse-demo: warning: qwen2.5.tokenizer.json not found; skipping vocab copy" >&2
fi

# Build and include the real Pulse WASM engine once integration (`pulse-wasm/`) lands.
if [ -f pulse-wasm/package.blood ] && [ -f pulse-wasm/js/pulse.js ]; then
  blood build pulse_wasm --target wasm32-unknown-unknown --emit cdylib --opt 3 --lto full -o "$DIST/pulse.wasm"
  cp pulse-wasm/js/pulse.js "$DIST/"
  if [ -d vein/kernels ]; then
    mkdir -p "$DIST/kernels"
    cp -R vein/kernels/* "$DIST/kernels/"
  fi
  if [ -f plasma-tok-wasm/js/plasma-tok.js ]; then
    cp plasma-tok-wasm/js/plasma-tok.js "$DIST/"
  fi
else
  echo "deploy-pulse-demo: pulse-wasm/ not yet present; built static assets + ?mock=1 engine only"
fi

# Verify no file in demo-pulse/dist exceeds Cloudflare Pages' 25 MiB (26,214,400 byte) per-file limit.
MAX_BYTES=26214400
for f in $(find "$DIST" -type f); do
  sz=$(wc -c < "$f" | tr -d ' ')
  if [ "$sz" -ge "$MAX_BYTES" ]; then
    echo "deploy-pulse-demo: refusing to bundle $f ($sz bytes >= 25 MiB Cloudflare Pages limit)" >&2
    exit 3
  fi
done

printf '/*\n  X-Content-Type-Options: nosniff\n  Referrer-Policy: no-referrer\n/*.wasm\n  Content-Type: application/wasm\n' > "$DIST/_headers"

if [ "${1:-}" = "--build-only" ]; then
  echo "built $DIST"
  exit 0
fi

WRANGLER=${WRANGLER:-$(command -v wrangler || echo "$HOME/.local/node/bin/wrangler")}
if [ -z "${CLOUDFLARE_API_TOKEN:-}" ] || [ -z "${CLOUDFLARE_ACCOUNT_ID:-}" ]; then
  "$WRANGLER" whoami >/dev/null 2>&1 || {
    echo "deploy-pulse-demo: no Cloudflare credentials (set CLOUDFLARE_API_TOKEN and CLOUDFLARE_ACCOUNT_ID, or put them in .env.local, or run wrangler login). Not deploying." >&2
    exit 4
  }
fi
LIST=$("$WRANGLER" pages project list 2>/dev/null || true)
if echo "$LIST" | grep -q "$PROJECT"; then
  echo "project $PROJECT exists; check it holds only this demo before overwriting:"
  "$WRANGLER" pages deployment list --project-name "$PROJECT" 2>&1 | head -8
  [ "${FORCE_REUSE:-}" = "1" ] || {
    echo "deploy-pulse-demo: refusing to overwrite an existing project without FORCE_REUSE=1 (so unrelated content is never replaced)." >&2
    exit 5
  }
else
  "$WRANGLER" pages project create "$PROJECT" --production-branch main --force
fi
"$WRANGLER" pages deploy "$DIST" --project-name "$PROJECT" --branch main --commit-dirty=true
