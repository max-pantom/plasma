// Mock implementation of the Step 2 contract Engine API (`docs/step-2-contract.md`),
// selected when the page is opened with `?mock=1` until `pulse-wasm/js/pulse.js` lands at integration.

import { EXPECTED_MODEL_BYTES } from "./cache.js";

const MOCK_REPLIES = [
  {
    match: /webgpu|gpu|shader|wgsl/i,
    tokens: [
      "WebGPU", " gives", " browser", " code", " direct", " compute", " shader", " access",
      " to", " the", " local", " GPU", ".", "\n\n",
      "In", " Plasma", " Pulse", ",", " Blood", " compiled", " to", " WebAssembly",
      " schedules", " WGSL", " kernels", " for", " quantized", " matrix", " multiplies", ",",
      " RMSNorm", ",", " RoPE", ",", " and", " attention", " while", " weights", " stay",
      " resident", " in", " GPU", " buffers", ".",
    ],
  },
  {
    match: /haiku|poem/i,
    tokens: [
      "Tokens", " flow", " like", " light", ",", "\n",
      "Weights", " rest", " quiet", " on", " the", " chip", "—", "\n",
      "Local", " words", " awake", ".",
    ],
  },
  {
    match: /fizzbuzz|blood|code|fn /i,
    tokens: [
      "```blood\n",
      "pub fn", " fizzbuzz", "(n: u64)", " {\n",
      "    for i in 1..n + 1 {\n",
      "        if i % 15 == 0 { println(\"FizzBuzz\") }\n",
      "        else if i % 3 == 0 { println(\"Fizz\") }\n",
      "        else if i % 5 == 0 { println(\"Buzz\") }\n",
      "        else { println(\"$i\") }\n",
      "    }\n",
      "}\n",
      "```",
    ],
  },
];

// Default reply includes a multi-byte UTF-8 character ("é" and "🚀") split across two
// token callbacks (`text: ""` then the completed character) to exercise the contract's
// streaming UTF-8 behavior end-to-end.
const DEFAULT_TOKENS = [
  "This", " is", " the", " Pulse", " mock", " engine", " (`?mock=1`)", ".", " ",
  "It", " exercises", " the", " Step", " 2", " engine", " contract", ":", " ",
  "streaming", " tokens", ",", " split", " UTF-8", " (", "", "café", " ", "", "🚀", ")", ",", " ",
  "abort", " handling", ",", " and", " live", " timing", " readouts", ".", "\n\n",
  "Once", " `pulse-wasm/js/pulse.js`", " is", " built", " at", " integration", ",", " ",
  "opening", " this", " page", " without", " `?mock=1`", " runs", " Qwen2.5-0.5B-Instruct", " (Q4_0)",
  " directly", " on", " WebGPU", ".",
];

function sleep(ms, signal) {
  return new Promise((resolve) => {
    if (signal?.aborted) { resolve(); return; }
    const id = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    function onAbort() {
      clearTimeout(id);
      resolve();
    }
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

function makeRng(seed) {
  let s = BigInt(seed || 0) & 0xffffffffffffffffn;
  return () => {
    s = (s + 0x9e3779b97f4a7c15n) & 0xffffffffffffffffn;
    let z = s;
    z = ((z ^ (z >> 30n)) * 0xbf58476d1ce4e5b9n) & 0xffffffffffffffffn;
    z = ((z ^ (z >> 27n)) * 0x94d049bb133111ebn) & 0xffffffffffffffffn;
    z = z ^ (z >> 31n);
    return Number(z >> 11n) / 9007199254740992;
  };
}

export async function load({ wasmUrl, modelUrl, tokenizerUrl, onProgress, onDeviceLost } = {}) {
  const t0 = performance.now();
  const stages = [
    { stage: "wasm", total: 184320, steps: 2, delay: 40 },
    { stage: "tokenizer", total: 7031645, steps: 2, delay: 45 },
    { stage: "weights", total: EXPECTED_MODEL_BYTES, steps: 5, delay: 45 },
    { stage: "gpu", total: EXPECTED_MODEL_BYTES, steps: 2, delay: 40 },
  ];
  for (const st of stages) {
    for (let i = 1; i <= st.steps; i++) {
      await sleep(st.delay);
      if (onProgress) {
        onProgress({
          stage: st.stage,
          loaded: Math.round((st.total * i) / st.steps),
          total: st.total,
        });
      }
    }
  }
  const loadMs = performance.now() - t0;
  let unloaded = false;
  let triggerLost = null;
  const lost = new Promise((resolve) => {
    triggerLost = (info) => {
      if (typeof onDeviceLost === "function") onDeviceLost(info);
      resolve(info);
    };
  });

  const infoObj = {
    model: "Qwen2.5-0.5B-Instruct Q4_0 (mock)",
    adapter: "Mock engine (?mock=1)",
    features: ["shader-f16"],
    limits: {
      maxBufferSize: 1073741824,
      maxStorageBufferBindingSize: 134217728,
      maxComputeWorkgroupSizeX: 256,
    },
    gpuBytes: EXPECTED_MODEL_BYTES,
    wasmBytes: 184320,
    loadMs,
    downloadBytes: EXPECTED_MODEL_BYTES,
    wasmUrl,
    modelUrl,
    tokenizerUrl,
  };

  return {
    lost,
    _simulateDeviceLost() {
      triggerLost?.({ reason: "destroyed", message: "Simulated WebGPU device loss." });
    },
    info() {
      return { ...infoObj };
    },
    unload() {
      unloaded = true;
    },
    async generate({
      messages = [],
      promptIds,
      maxTokens = 256,
      temperature = 0.7,
      topP = 0.8,
      seed = 42,
      ignoreEos = false,
      signal,
      onToken,
    } = {}) {
      if (unloaded) throw new Error("Engine has been unloaded.");
      const tStart = performance.now();
      const lastUser = [...messages].reverse().find((m) => m.role === "user")?.content || "";
      const promptTokens = promptIds
        ? promptIds.length
        : Math.max(12, Math.ceil(lastUser.length / 4) + 24);

      const tokenizeMs = 0.8;
      const prefillMs = 28 + Math.min(80, promptTokens * 0.25);
      await sleep(prefillMs, signal);

      if (signal?.aborted) {
        return {
          ids: new Uint32Array(0),
          text: "",
          finishReason: "abort",
          stats: {
            promptTokens,
            newTokens: 0,
            tokenizeMs,
            prefillMs: performance.now() - tStart,
            ttftMs: 0,
            decodeMs: 0,
            decodeTokensPerSec: 0,
          },
        };
      }

      const matched = MOCK_REPLIES.find((r) => r.match.test(lastUser));
      const baseTokens = matched ? matched.tokens : DEFAULT_TOKENS;
      const rng = makeRng(seed);
      const ids = [];
      let text = "";
      let firstTokenAt = 0;
      let finishReason = "stop";
      const limit = Math.max(0, Number(maxTokens) || 0);

      for (let i = 0; i < limit; i++) {
        if (signal?.aborted) {
          finishReason = "abort";
          break;
        }
        if (i >= baseTokens.length) {
          if (!ignoreEos) {
            finishReason = "stop";
            break;
          }
        }
        const piece = baseTokens[i % baseTokens.length];
        const id = 1000 + ((i * 37 + (temperature > 0 ? Math.floor(rng() * 17) : 0)) % 150000);
        if (i > 0) {
          const jitter = temperature > 0 && topP > 0 ? Math.floor(rng() * 8) : 0;
          await sleep(16 + jitter, signal);
          if (signal?.aborted) {
            finishReason = "abort";
            break;
          }
        }
        if (firstTokenAt === 0) firstTokenAt = performance.now();
        ids.push(id);
        text += piece;
        if (onToken) onToken({ id, text: piece });
        if (i + 1 === limit && (i + 1 < baseTokens.length || ignoreEos)) {
          finishReason = "length";
        }
      }

      const tEnd = performance.now();
      const newTokens = ids.length;
      const ttftMs = firstTokenAt > 0 ? firstTokenAt - tStart : 0;
      const decodeMs = firstTokenAt > 0 && newTokens > 1 ? tEnd - firstTokenAt : 0;
      const decodeTokensPerSec =
        newTokens > 1 && decodeMs > 0 ? (newTokens - 1) / (decodeMs / 1000) : 0;

      return {
        ids: Uint32Array.from(ids),
        text,
        finishReason,
        stats: {
          promptTokens,
          newTokens,
          tokenizeMs,
          prefillMs,
          ttftMs,
          decodeMs,
          decodeTokensPerSec,
        },
      };
    },
  };
}
