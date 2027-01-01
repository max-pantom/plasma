#!/bin/sh
# Builds the WASM module, assembles demo/dist and deploys it to the Cloudflare Pages project `plasma-tok-demo`.
# Credentials come from the environment (CLOUDFLARE_API_TOKEN, CLOUDFLARE_ACCOUNT_ID) or a gitignored `.env.local`.
# Only demo/dist is uploaded. Use `--build-only` to assemble demo/dist without deploying.
set -eu
cd "$(dirname "$0")/.."
. scripts/env.sh
PROJECT=plasma-tok-demo
[ -f .env.local ] && { set -a; . ./.env.local; set +a; }

blood build plasma_tok_wasm --target wasm32-unknown-unknown --emit cdylib --opt 3 --lto full -o demo/dist/plasma_tok.wasm
mkdir -p demo/dist/vocab
cp demo/index.html demo/style.css demo/app.js demo/src/icons.js demo/dist/
[ -d node_modules/typescript ] || npm ci --no-audit --no-fund
node scripts/build-ts.ts
cp plasma-tok-wasm/js/plasma-tok.js demo/dist/
# only vocabularies whose licences allow redistribution are hosted: GPT-2 (MIT) and Qwen 2.5 (Apache-2.0). Never Llama 3.
cp data/vocab/gpt2.tokenizer.json data/vocab/qwen2.5.tokenizer.json demo/dist/vocab/
printf '/*\n  X-Content-Type-Options: nosniff\n  Referrer-Policy: no-referrer\n/*.wasm\n  Content-Type: application/wasm\n' > demo/dist/_headers
[ "${1:-}" = "--build-only" ] && { echo "built demo/dist"; exit 0; }

WRANGLER=${WRANGLER:-$(command -v wrangler || echo "$HOME/.local/node/bin/wrangler")}
if [ -z "${CLOUDFLARE_API_TOKEN:-}" ] || [ -z "${CLOUDFLARE_ACCOUNT_ID:-}" ]; then
  # an interactive `wrangler login` also works; check it without printing secrets
  "$WRANGLER" whoami >/dev/null 2>&1 || { echo "deploy-demo: no Cloudflare credentials (set CLOUDFLARE_API_TOKEN and CLOUDFLARE_ACCOUNT_ID, or put them in .env.local, or run wrangler login). Not deploying." >&2; exit 4; }
fi
LIST=$("$WRANGLER" pages project list 2>/dev/null || true)
if echo "$LIST" | grep -q "$PROJECT"; then
  echo "project $PROJECT exists; check it holds only this demo before overwriting:"
  "$WRANGLER" pages deployment list --project-name "$PROJECT" 2>&1 | head -8
  [ "${FORCE_REUSE:-}" = "1" ] || { echo "deploy-demo: refusing to overwrite an existing project without FORCE_REUSE=1 (so unrelated content is never replaced)." >&2; exit 5; }
else
  "$WRANGLER" pages project create "$PROJECT" --production-branch main --force  # --force: wrangler >= 4.17x otherwise delegates project creation to Workers
fi
"$WRANGLER" pages deploy demo/dist --project-name "$PROJECT" --branch main --commit-dirty=true
