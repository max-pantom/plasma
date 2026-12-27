// Browser Cache Storage helper for Hugging Face GGUF weights (~429 MB).
// Cloudflare Pages caps individual files at 25 MB, so model weights are fetched cross-origin
// from Hugging Face and cached locally in the browser's Cache Storage API.

export const WEIGHTS_CACHE_NAME = "plasma-pulse-weights-v1";
export const DEFAULT_MODEL_URL =
  "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_0.gguf";
export const EXPECTED_MODEL_BYTES = 428730208;

export function hasCacheStorage() {
  return typeof caches !== "undefined" && typeof caches.open === "function";
}

export async function isWeightsCached(url = DEFAULT_MODEL_URL) {
  if (!hasCacheStorage()) return false;
  try {
    const cache = await caches.open(WEIGHTS_CACHE_NAME);
    const hit = await cache.match(url);
    return Boolean(hit);
  } catch {
    return false;
  }
}

export async function clearWeightsCache() {
  if (!hasCacheStorage()) return false;
  try {
    return await caches.delete(WEIGHTS_CACHE_NAME);
  } catch {
    return false;
  }
}

/**
 * Fetches `url` (or reads it from Cache Storage), reporting byte progress via `onProgress`.
 * Returns `{ objectUrl, bytes, cached, revoke }` so the caller can hand `objectUrl` directly
 * to `load({ modelUrl: objectUrl, ... })` without re-downloading across reloads.
 */
export async function fetchCachedModel(url, { onProgress, signal } = {}) {
  let cache = null;
  if (hasCacheStorage()) {
    try {
      cache = await caches.open(WEIGHTS_CACHE_NAME);
      const hit = await cache.match(url);
      if (hit) {
        const lenHdr = Number(hit.headers.get("content-length") || 0);
        if (onProgress) onProgress({ stage: "cache", loaded: 0, total: lenHdr || EXPECTED_MODEL_BYTES });
        const blob = await hit.blob();
        if (onProgress) onProgress({ stage: "cache", loaded: blob.size, total: blob.size });
        const objectUrl = URL.createObjectURL(blob);
        return { objectUrl, bytes: blob.size, cached: true, revoke: () => URL.revokeObjectURL(objectUrl) };
      }
    } catch {
      cache = null;
    }
  }

  const res = await fetch(url, { mode: "cors", signal });
  if (!res.ok) {
    throw new Error(`Could not download model weights (HTTP ${res.status} from ${new URL(url).host})`);
  }
  const total = Number(res.headers.get("content-length") || 0) || EXPECTED_MODEL_BYTES;
  if (onProgress) onProgress({ stage: "download", loaded: 0, total });

  let blob;
  if (res.body && typeof res.body.getReader === "function") {
    const reader = res.body.getReader();
    const chunks = [];
    let loaded = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      loaded += value.byteLength;
      if (onProgress) onProgress({ stage: "download", loaded, total: Math.max(total, loaded) });
    }
    blob = new Blob(chunks, { type: "application/octet-stream" });
  } else {
    blob = await res.blob();
    if (onProgress) onProgress({ stage: "download", loaded: blob.size, total: blob.size });
  }

  if (cache) {
    try {
      const stored = new Response(blob, {
        status: 200,
        headers: {
          "Content-Type": "application/octet-stream",
          "Content-Length": String(blob.size),
        },
      });
      await cache.put(url, stored);
    } catch {
      // Storage quota or private browsing: keep going with the in-memory blob.
    }
  }

  const objectUrl = URL.createObjectURL(blob);
  return { objectUrl, bytes: blob.size, cached: false, revoke: () => URL.revokeObjectURL(objectUrl) };
}
