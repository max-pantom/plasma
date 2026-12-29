// Mock of the Pulse engine API (docs/launch-contract.md), used when the page is opened with `?mock=1`.
// No model, no GPU, no network. `&simulate=<name>[,<name>]` picks a state to look at:
//   saved, partial        a model already saved, or half downloaded
//   slow, fast            download speed
//   network               the connection drops once, half way; resume works
//   storage               too little storage to save the model
//   gpu-limits, unsupported-model, check-network   checkModel refuses, with that reason
//   no-webgpu             handled by the page itself
//   device-lost           the GPU is lost right after loading
//   gpu-lost-midway       the GPU is lost while answering
//   long                  long, awkward answers (code, tables, very long words, raw HTML)
//   context               the context window fills after two turns
//   gen-error             the first answer fails
//   load-error            loading fails (out of GPU memory)
//   big                   the page offers the 7B models too, to show the large-download warnings
import { MODELS } from "./models.js";

const SIM = new Set((new URLSearchParams(globalThis.location?.search).get("simulate") || "").split(",").filter(Boolean));
const STORE = "pulse-mock-saved";

const read = () => { try { return JSON.parse(localStorage.getItem(STORE)) || {}; } catch { return {}; } };
const write = (value) => { try { localStorage.setItem(STORE, JSON.stringify(value)); } catch {} };
const modelFor = (url) => MODELS.find((m) => m.modelUrl === url) || MODELS[0];
const once = (name) => {
  if (!SIM.has(name)) return false;
  const key = "pulse-mock-" + name;
  if (sessionStorage.getItem(key)) return false;
  sessionStorage.setItem(key, "1");
  return true;
};

// Preseed saved states once per tab, so deleting works afterwards.
if ((SIM.has("saved") || SIM.has("partial")) && once(SIM.has("saved") ? "saved" : "partial")) {
  const m = MODELS[0];
  write({ [m.modelUrl]: { tiedOutput: true, bytes: SIM.has("saved") ? m.downloadBytes : Math.round(m.downloadBytes * 0.43), complete: SIM.has("saved") } });
}

const abortError = () => new DOMException("The operation was aborted.", "AbortError");
function sleep(ms, signal) {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) return reject(abortError());
    const id = setTimeout(() => { signal?.removeEventListener("abort", stop); resolve(); }, ms);
    const stop = () => { clearTimeout(id); reject(abortError()); };
    signal?.addEventListener("abort", stop, { once: true });
  });
}

export async function listSavedModels() {
  return Object.entries(read()).map(([url, v]) => ({ url, ...v }));
}
export async function deleteSavedModel(url) {
  const saved = read();
  const had = url in saved;
  delete saved[url];
  write(saved);
  return had;
}
export async function isWeightsCached(url) { return Boolean(read()[url]?.complete); }
export async function clearWeightsCache() { write({}); return true; }

export async function checkModel({ modelUrl, signal } = {}) {
  await sleep(300, signal);
  const m = modelFor(modelUrl);
  const cachedBytes = read()[modelUrl]?.bytes || 0;
  const storageFree = SIM.has("storage") ? 61_000_000 : 60_000_000_000;
  let reason = null;
  if (SIM.has("gpu-limits")) reason = "gpu-limits";
  else if (SIM.has("unsupported-model")) reason = "unsupported-model";
  else if (SIM.has("check-network")) reason = "network";
  else if (storageFree < m.downloadBytes - cachedBytes) reason = "storage";
  return {
    ok: !reason, reason, name: m.name, contextLength: m.contextLength,
    downloadBytes: m.downloadBytes, gpuBytes: m.gpuBytes, cachedBytes, storageFree,
  };
}

export async function load({ modelUrl, cacheWeights = true, onProgress, onDeviceLost, signal } = {}) {
  const t0 = performance.now();
  const m = modelFor(modelUrl);
  const total = m.downloadBytes;
  const report = (stage, loaded = 0, size = total) => onProgress?.({ stage, loaded, total: size });
  report("wasm", 0, 0);
  await sleep(60, signal);
  const entry = read()[modelUrl];
  const cached = Boolean(entry?.complete);
  const keep = cacheWeights && !SIM.has("storage");
  let loaded = cached ? 0 : entry?.bytes || 0;
  const seconds = SIM.has("slow") ? 45 : SIM.has("fast") || cached ? 0.5 : 5;
  const step = total / (seconds * 10);
  const drop = !cached && once("network");
  while (loaded < total) {
    await sleep(100, signal);
    loaded = Math.min(total, loaded + Math.round(step * (0.8 + 0.4 * Math.random())));
    if (keep && !cached) write({ ...read(), [modelUrl]: { tiedOutput: true, bytes: loaded, complete: false } });
    report(cached ? "cache" : "download", loaded);
    if (drop && loaded > total * 0.5) throw new TypeError("network error");
  }
  report("upload", total);
  await sleep(250, signal);
  if (SIM.has("load-error")) throw Error("Pulse: too little GPU memory to allocate the model and KV cache");
  report("tokenizer", 0, 0);
  await sleep(120, signal);
  if (keep) write({ ...read(), [modelUrl]: { tiedOutput: true, bytes: total, complete: true } });
  report("ready", total);
  return makeEngine(m, { cached, cacheAvailable: cached || keep, loadMs: performance.now() - t0, onDeviceLost });
}

const LONG_WORD = "pneumonoultramicroscopicsilicovolcanoconiosis".repeat(5);
const LONG = [
  "## A deliberately awkward answer\n\n",
  "Here is **bold**, *italic*, `inline code` and a [link](https://huggingface.co/Qwen). ",
  "Raw HTML stays text: <img src=x onerror=alert(1)> <script>alert(2)</script> and [a bad link](javascript:alert(3)).\n\n",
  "A very long word: " + LONG_WORD + "\n\n",
  "1. First step\n2. Second step, which runs on for long enough that it wraps onto a second line on every phone\n   - a nested point\n3. Third step\n\n",
  "> A quoted line from somewhere.\n\n",
  "| Kernel | What it does | Where it runs | Notes |\n|---|---|---|---|\n| matmul_q4 | 4-bit matrix multiply | GPU | most of the prefill time |\n| softmax | turns scores into chances | GPU | small |\n\n",
  "```javascript\n// " + "a very long comment line ".repeat(12) + "\n",
  Array.from({ length: 60 }, (_, i) => `const value${i} = compute(${i}, { retries: 3, label: "row-${i}" });\n`).join(""),
  "```\n\nThat is the end.",
].join("");

const REPLIES = [
  [/haiku|poem|rain/i, "Rain on the window,\nthe fan turns, the chip is warm.\nWords stay in the room."],
  [/code|function|javascript|python|reverse/i, "Here is one way to reverse a string:\n\n```javascript\nfunction reverse(text) {\n  return Array.from(text).reverse().join(\"\");\n}\n```\n\n`Array.from` splits by code point, so emoji and accents survive better than with `split(\"\")`."],
  [/email|deadline/i, "**Subject: A little more time on the report**\n\nHi Sam,\n\nCould I have until Friday to send the report? I want to check the figures once more before you see them.\n\nThank you,\nAlex"],
  [/gpu|webgpu|shader/i, "A GPU is many small workers doing the same sum at once.\n\n- A CPU has a few fast, flexible cores.\n- A GPU has **thousands** of simpler ones.\n\nA language model is mostly large grids of numbers multiplied together, so it suits a GPU well."],
];
const DEFAULT_REPLY = "This is the **mock engine** (`?mock=1`), so no model is running. It streams a written answer to show how the page behaves: tokens arrive one at a time, you can stop them, and the timings are simulated. Café, naïve and 東京 arrive intact.";

const pieces = (text) => text.match(/\s*[^\s]{1,5}|\s+/g) || [];

function makeEngine(model, { cached, cacheAvailable, loadMs, onDeviceLost }) {
  let unloaded = false, isLost = false, resolveLost;
  const lost = new Promise((resolve) => { resolveLost = resolve; });
  const lose = () => {
    isLost = true;
    const error = Error("Capillary: WebGPU device lost: destroyed Simulated WebGPU device loss.");
    onDeviceLost?.(error);
    resolveLost(error);
  };
  return {
    lost,
    _simulateDeviceLost: lose,
    info: () => ({
      model: model.name + " (mock)", adapter: "Mock engine", features: [], limits: {}, gpuBytes: model.gpuBytes,
      wasmBytes: 0, loadMs, downloadBytes: model.downloadBytes, cached, cacheAvailable, contextLength: model.contextLength,
    }),
    unload() { unloaded = true; },
    async generate({ messages = [], maxTokens = 128, seed = 0, signal, onToken } = {}) {
      if (unloaded) throw Error("Engine has been unloaded.");
      if (isLost) throw Error("Capillary: WebGPU device lost");
      const start = performance.now();
      const turns = messages.filter((m) => m.role !== "system");
      const prompt = turns.at(-1)?.content || "";
      const promptTokens = 24 + Math.ceil(messages.reduce((n, m) => n + m.content.length, 0) / 4);
      if (promptTokens + maxTokens - 1 > 4096 && prompt.length > 8000) throw RangeError(`Pulse context limit is 4096 tokens (prompt ${promptTokens}, completion ${maxTokens})`);
      if (SIM.has("context") && turns.length > 3) throw RangeError("Pulse context limit is 4096 tokens (prompt has 4200)");
      if (once("gen-error")) throw Error("Pulse GPU returned an invalid token ID 4294967295");
      let text = "", n = 0, first = 0, finishReason = "stop";
      const reply = SIM.has("long") ? LONG : (REPLIES.find(([re]) => re.test(prompt))?.[1] ?? DEFAULT_REPLY);
      const all = pieces(reply);
      try {
        await sleep(SIM.has("slow") ? 2500 : 180, signal);
        for (const piece of all) {
          if (n === maxTokens) { finishReason = "length"; break; }
          if (SIM.has("gpu-lost-midway") && n === 14) { lose(); throw Error("Capillary: WebGPU device lost"); }
          if (n) await sleep(SIM.has("long") ? 3 : 14 + ((seed + n) % 9), signal);
          else first = performance.now();
          if (signal?.aborted) throw abortError();
          n++;
          text += piece;
          onToken?.({ id: n, text: piece });
        }
      } catch (error) {
        if (error.name !== "AbortError") throw error;
        finishReason = "abort";
      }
      const decodeMs = n > 1 ? performance.now() - first : 0;
      return {
        ids: new Uint32Array(n), text, finishReason,
        stats: { promptTokens, newTokens: n, ttftMs: n ? first - start : 0, decodeMs, decodeTokensPerSec: decodeMs > 0 ? (n - 1) * 1000 / decodeMs : 0 },
      };
    },
  };
}
