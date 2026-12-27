// A stand-in for pulse-wasm/js/pulse.js with the contract's API. It runs no model.
//   ?mode=timing  (default) made-up tokens at a fixed pace, to run the benchmark harness end to end
//   ?mode=replay  plays back golden/ answers, to prove the correctness checks pass and fail
//                 &fault=short (timing mode: stops early, the harness must refuse it)
//                 &fault=none|near-tie|wrong-token|wrong-logits|bad-template|bad-stream|wrong-eos|no-abort|unseeded|heldout-only
// Its numbers and passes say nothing about any real engine.
const q = new URL(import.meta.url).searchParams;
const mode = q.get("mode") || "timing";
const fault = q.get("fault") || "none";
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const eq = (a, b) => a.length === b.length && a.every((x, i) => x === b[i]);

export async function load({ onProgress } = {}) {
  const t0 = performance.now();
  onProgress?.({ stage: "mock", loaded: 1, total: 1 });
  let ref = null;
  const here = "/repo/tests/locked/step2";
  if (mode === "replay") ref = await (await fetch(`${here}/golden/reference.json`)).json();
  // timing mode knows the benchmark prompts' lengths, because it has no tokenizer
  const work = mode === "timing" ? await (await fetch("/repo/bench/step2/workloads.json")).json() : [];

  // near-tie fault: at one step whose top two reference logits are within the margin, pick the second
  let tie = null;
  if (ref && fault === "near-tie")
    for (const c of ref.cases) {
      const i = c.top.findIndex((t, k) => k > 0 && t[0][1] - t[1][1] <= 0.05);
      if (i > 0) { tie = { c, i }; break; }
    }

  const find = (ids) => {
    for (const c of ref.cases) {
      const p = c.promptIds.length;
      if (ids.length >= p && eq(ids.slice(0, p), c.promptIds) && eq(ids.slice(p), c.ids.slice(0, ids.length - p)))
        return { c, at: ids.length - p };
    }
    return null;
  };

  let unseeded = 0;
  function answer(ids, a) {
    if (!ref) return Array.from({ length: a.maxTokens }, (_, i) => 1000 + ((ids.length * 31 + i * 17) % 500));
    const hit = find(ids);
    if (!hit) return Array.from({ length: a.maxTokens }, () => 0);
    const { c, at } = hit;
    let out = c.ids.slice(at, at + a.maxTokens);
    if (a.temperature > 0) out = out.map((x, i) => x + 1 + (fault === "unseeded" ? ++unseeded + i : a.seed || 0) % 7);
    if (fault === "wrong-token" && c.name === "code-python" && at === 0) out[5] = c.top[5][3][0];
    if (fault === "heldout-only" && c.split === "heldout" && at === 0) out[2] = 11;
    if (fault === "wrong-eos" && c.finishReason === "stop") out = out.slice(0, -1).concat(c.ids[0], c.ids[0]);
    if (tie && c === tie.c && at === 0) out[tie.i] = c.top[tie.i][1][0];
    return out;
  }

  return {
    async generate({ messages, promptIds, maxTokens, temperature = 0, seed, signal, onToken }) {
      const start = performance.now();
      let ids, fromMessages = false;
      if (promptIds) ids = Array.from(promptIds);
      else {
        fromMessages = true;
        const c = ref?.cases.find((c) => JSON.stringify(c.messages) === JSON.stringify(messages));
        const w = work.find((w) => JSON.stringify(w.messages) === JSON.stringify(messages));
        ids = (c || w)?.promptIds.slice() ?? Array.from({ length: Math.ceil(JSON.stringify(messages).length / 4) }, () => 1);
        if (fault === "bad-template") ids = ids.slice(0, -1);
      }
      const want = answer(fault === "bad-template" && fromMessages ? ids.concat(0) : ids, { maxTokens, temperature, seed });
      const out = [];
      let text = "", first = 0, finishReason = "length";
      const c = ref && find(ids)?.c;
      // text: split the reference text across the tokens (no decoder in the mock)
      const full = c ? c.text : "";
      if (mode === "timing") await sleep(20);
      for (let i = 0; i < want.length; i++) {
        if (signal?.aborted && fault !== "no-abort") { finishReason = "abort"; break; }
        if (mode === "timing" && fault === "short" && i === 100) break;
        if (mode === "timing" && i) await sleep(4);
        else await 0;
        first ||= performance.now();
        out.push(want[i]);
        const piece = c && i === want.length - 1 ? full : "";
        const isEnd = c?.finishReason === "stop" && i === want.length - 1 && !temperature;
        text += piece;
        onToken?.({ id: want[i], text: fault === "bad-stream" && piece ? piece.slice(1) : piece });
        if (isEnd) finishReason = "stop";
      }
      const end = performance.now();
      return {
        ids: Uint32Array.from(out), promptIds: Uint32Array.from(ids), text, finishReason,
        stats: { promptTokens: ids.length, newTokens: out.length, tokenizeMs: 0, prefillMs: first - start, ttftMs: first - start,
          decodeMs: end - first, decodeTokensPerSec: ((out.length - 1) * 1000) / Math.max(1e-6, end - first) },
      };
    },
    async logits(promptIds) {
      const hit = find(Array.from(promptIds));
      const res = await fetch(`${here}/golden/logits/${hit.c.name}.primary.f16.gz`);
      const u = new Uint16Array(await new Response(res.body.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer());
      return Float32Array.from(u, (h) => {
        const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, m = h & 1023;
        const v = s * (e === 0 ? m * 2 ** -24 : (1024 + m) * 2 ** (e - 25));
        return fault === "wrong-logits" ? v + 0.5 * Math.sin(m) : v;
      });
    },
    info: () => ({ model: "mock", adapter: "none", features: [], limits: {}, gpuBytes: 0, wasmBytes: 0, loadMs: performance.now() - t0, downloadBytes: 0 }),
    unload() {},
  };
}
