#!/bin/sh
# Assembles demo-pulse/dist and deploys it to the Cloudflare Pages project `plasma-pulse-demo`.
# Credentials come from the environment (CLOUDFLARE_API_TOKEN, CLOUDFLARE_ACCOUNT_ID) or a gitignored `.env.local`.
# Model weights are NOT bundled here because Cloudflare Pages has a 25 MB per-file limit; the page fetches
# them (about 284 MB of the 429 MB GGUF) cross-origin from Hugging Face and caches them in the browser.
# Use `--build-only` to assemble demo-pulse/dist without deploying.
set -eu
BUILD_ONLY=0
if [ "$#" -gt 1 ]; then
  echo "deploy-pulse-demo: expected at most one argument (--build-only)" >&2
  exit 2
fi
case "${1:-}" in
  "") ;;
  --build-only) BUILD_ONLY=1 ;;
  *) echo "deploy-pulse-demo: unknown argument: $1 (expected --build-only)" >&2; exit 2 ;;
esac
cd "$(dirname "$0")/.."
. scripts/env.sh
PROJECT=plasma-pulse-demo

DIST=demo-pulse/dist
rm -rf "$DIST"
mkdir -p "$DIST/src" "$DIST/fonts" "$DIST/vocab" "$DIST/logo"

# Static page assets and mock engine (?mock=1)
for asset in index.html how.html benchmarks.html docs.html family.html cell.html pulse.html vein.html capillary.html 404.html \
  style.css pulse.css chat.css app.js chat.js site.js docs.js vein.js rays.js stream.js logo.js morph.js pulse-404.svg pulse-mark.svg pulse-wordmark.svg \
  models.js markdown.js figures.js figs.js charts.js cache.js mock-engine.js \
  favicon.ico favicon.svg apple-touch-icon.png og.png llms.txt robots.txt sitemap.xml; do
  cp "demo-pulse/$asset" "$DIST/"
done
# Morphing text (npm package torph, MIT).
[ -d node_modules/torph ] || npm ci --no-audit --no-fund
{ echo "/*! torph, MIT, https://github.com/lochie/torph"; cat node_modules/torph/LICENSE; echo "*/"; cat node_modules/torph/dist/index.mjs; } > "$DIST/torph.js"
cp demo-pulse/src/icons.js "$DIST/src/"
cp demo-pulse/logo/*.svg "$DIST/logo/"
mkdir -p "$DIST/data"
cp demo-pulse/data/benchmarks.json "$DIST/data/"
# The repository link is added only once SOURCE_URL in models.js names a public one.
SOURCE_URL=$(sed -n 's/^export const SOURCE_URL = "\(.*\)";.*/\1/p' demo-pulse/models.js)
[ -z "$SOURCE_URL" ] || printf '\nSource: %s\n' "$SOURCE_URL" >> "$DIST/llms.txt"
# Self-hosted Geist and Commit Mono (SIL OFL), with their licences.
cp demo-pulse/fonts/*.woff2 demo-pulse/fonts/LICENSE-*.txt "$DIST/fonts/"

# Qwen 2.5 vocabulary (Apache-2.0, ~7 MB, well under Cloudflare Pages' 25 MB limit). Never Llama 3.
VOCAB_SRC=""
if [ -n "${PULSE_DATA:-}" ] && [ -f "$PULSE_DATA/vocab/qwen2.5.tokenizer.json" ]; then
  VOCAB_SRC="$PULSE_DATA/vocab/qwen2.5.tokenizer.json"
else
  for cand in data/vocab/qwen2.5.tokenizer.json /Users/mac/Desktop/code/plasma/data/vocab/qwen2.5.tokenizer.json; do
    if [ -f "$cand" ]; then VOCAB_SRC="$cand"; break; fi
  done
fi
if [ -z "$VOCAB_SRC" ]; then
  echo "deploy-pulse-demo: data/vocab/qwen2.5.tokenizer.json is required" >&2
  exit 2
fi
cp "$VOCAB_SRC" "$DIST/vocab/qwen2.5.tokenizer.json"

blood build pulse_wasm --target wasm32-unknown-unknown --emit cdylib --opt 3 --lto full -o "$DIST/pulse.wasm"
test -s "$DIST/pulse.wasm"
mkdir -p "$DIST/pulse-wasm/js" "$DIST/vein/js" "$DIST/vein/kernels"
[ -d node_modules/typescript ] || npm ci --no-audit --no-fund
node scripts/build-ts.ts
cp pulse-wasm/js/pulse.js pulse-wasm/js/kv.js "$DIST/pulse-wasm/js/"
cp vein/js/capillary.js "$DIST/vein/js/"
cp vein/kernels/manifest.json vein/kernels/*.wgsl "$DIST/vein/kernels/"

node scripts/stamp-site.ts "$DIST"

# Verify no file in demo-pulse/dist exceeds Cloudflare Pages' 25 MiB (26,214,400 byte) per-file limit.
MAX_BYTES=26214400
find "$DIST" -type f -exec sh -eu -c '
  max_bytes=$1
  shift
  for f do
    sz=$(wc -c < "$f")
    if [ "$sz" -ge "$max_bytes" ]; then
      echo "deploy-pulse-demo: refusing to bundle $f ($sz bytes >= 25 MiB Cloudflare Pages limit)" >&2
      exit 3
    fi
  done
' sh "$MAX_BYTES" {} + || exit 3

# The page may only talk to its own origin, to Signal (usage analytics) and to Hugging Face, where the model
# lives (which redirects downloads to *.hf.co). Model output is rendered without HTML; the policy is the second line of defence.
cat > "$DIST/_headers" <<'HEADERS'
/*
  Content-Security-Policy: default-src 'self'; script-src 'self' 'wasm-unsafe-eval' https://signal.primitive8.cc; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self' https://huggingface.co https://*.huggingface.co https://*.hf.co https://signal.primitive8.cc; object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'
  X-Content-Type-Options: nosniff
  Referrer-Policy: no-referrer
/*.wasm
  Content-Type: application/wasm
HEADERS

if [ "$BUILD_ONLY" = "1" ]; then
  echo "built $DIST"
  exit 0
fi

[ -f .env.local ] && { set -a; . ./.env.local; set +a; }
WRANGLER=${WRANGLER:-$(command -v wrangler || echo "$HOME/.local/node/bin/wrangler")}
if [ -z "${CLOUDFLARE_API_TOKEN:-}" ] || [ -z "${CLOUDFLARE_ACCOUNT_ID:-}" ]; then
  "$WRANGLER" whoami >/dev/null 2>&1 || {
    echo "deploy-pulse-demo: no Cloudflare credentials (set CLOUDFLARE_API_TOKEN and CLOUDFLARE_ACCOUNT_ID, or put them in .env.local, or run wrangler login). Not deploying." >&2
    exit 4
  }
fi
LIST=$("$WRANGLER" pages project list --json)
EXISTS=$(printf '%s\n' "$LIST" | node -e '
  const projects = JSON.parse(require("node:fs").readFileSync(0, "utf8"));
  console.log(projects.some(project => project["Project Name"] === process.argv[1]));
' "$PROJECT")
if [ "$EXISTS" = true ]; then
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
