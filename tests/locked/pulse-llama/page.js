// Runs in the browser. `smol` drives one SmolLM2 file through the public engine API and checks it against golden/.
// `qwen` runs the unmodified base engine and the current one side by side on Qwen2.5 0.5B.

const HERE = "/repo/tests/locked/pulse-llama";
const getJson = async (url) => (await fetch(url)).json();
const gunzip = async (url) =>
  new Uint8Array(await new Response((await fetch(url)).body.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer());

function f16ToF32(bytes) {
  const u = new Uint16Array(bytes.buffer, bytes.byteOffset, bytes.length / 2);
  const out = new Float32Array(u.length);
  for (let i = 0; i < u.length; i++) {
    const h = u[i], s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, m = h & 1023;
    out[i] = s * (e === 0 ? m * 2 ** -24 : e === 31 ? (m ? NaN : Infinity) : (1024 + m) * 2 ** (e - 25));
  }
  return out;
}

const same = (a, b) => a.length === b.length && Array.prototype.every.call(a, (x, i) => x === b[i]);
const median = (l) => [...l].sort((a, b) => a - b)[(l.length - 1) >> 1];

// A stand-in engine that replays the key, to show that the checks pass on right answers and fail on wrong ones.
function mockLoader(ref, tokens, logitsOf, fault) {
  const byPrompt = new Map(ref.cases.map((c) => [c.promptIds.join(), c]));
  const byMessages = new Map(ref.cases.map((c) => [JSON.stringify(c.messages), c.promptIds]));
  for (const t of [...tokens.dev, ...tokens.heldout]) byMessages.set(JSON.stringify([{ role: "user", content: t.text }]), t.chat);
  return async () => ({
    async generate({ messages, promptIds, maxTokens, onToken }) {
      let prompt = Array.from(promptIds ?? byMessages.get(JSON.stringify(messages)));
      if (fault === "bad-template" && messages) prompt = [...prompt, 0];
      const c = byPrompt.get(prompt.join());
      let ids = [], finishReason = "length", text = "";
      if (c && maxTokens) {
        ids = c.ids.slice(0, maxTokens);
        finishReason = c.finishReason;
        if (finishReason === "stop") ids = ids.slice(0, -1);
        if (fault === "wrong-token" || (fault === "heldout-only" && c.split === "heldout")) ids[1] = 5;
        text = c.text;
        ids.forEach((id, i) => onToken?.({ id, text: i ? "" : text }));
      } else if (!c) {
        // a forced continuation of a case does not occur in a replay
        ids = [];
      }
      return { ids, promptIds: Uint32Array.from(prompt), text, finishReason,
        stats: { promptTokens: prompt.length, newTokens: ids.length, ttftMs: 1, decodeTokensPerSec: 1 } };
    },
    async logits(promptIds) {
      const out = await logitsOf(byPrompt.get(Array.from(promptIds).join()).name);
      if (fault === "wrong-logits") out[byPrompt.get(Array.from(promptIds).join()).ids[0]] += 1;
      return out;
    },
    info: () => ({ loadMs: 1, gpuBytes: 1 }),
    unload() {},
  });
}

export async function smol({ size, loadArgs, mock }) {
  const ref = await getJson(`${HERE}/golden/${size}.json`);
  const tol = await getJson("/repo/tests/locked/step2/tolerance.json");
  const tokens = JSON.parse(new TextDecoder().decode(await gunzip(`${HERE}/golden/tokens.json.gz`)));
  const logitsOf = async (name) => f16ToF32(await gunzip(`${HERE}/golden/logits/${size}/${name}.f16.gz`));
  const eog = new Set(ref.meta.eogIds);
  const trim = (ids) => (ids.length && eog.has(ids[ids.length - 1]) ? ids.slice(0, -1) : ids);
  const load = mock === null ? (await import("/repo/pulse-wasm/js/pulse.js")).load : mockLoader(ref, tokens, logitsOf, mock);
  const args = { ...loadArgs, cacheWeights: false };

  async function checkCase(engine, c) {
    const failures = [];
    const fail = (m) => failures.push(m);
    let ties = 0, logits = null;
    const call = async (a) => {
      const seen = { ids: [], text: "" };
      const r = await engine.generate({ temperature: 0, ...a, onToken: (t) => (seen.ids.push(t.id), (seen.text += t.text)) });
      r.ids = Array.from(r.ids);
      return { r, seen };
    };
    try {
      const request = { promptIds: Uint32Array.from(c.promptIds), maxTokens: c.maxTokens, ignoreEos: c.ignoreEos };
      const { r, seen } = await call(request);
      if (!same(seen.ids, r.ids)) fail("onToken ids differ from result ids");
      if (seen.text !== r.text) fail("concatenated onToken text differs from result text");
      if (r.finishReason !== c.finishReason) fail(`finishReason ${r.finishReason}, want ${c.finishReason}`);
      const m = await call({ messages: c.messages, maxTokens: c.maxTokens, ignoreEos: c.ignoreEos });
      if (!same(Array.from(m.r.promptIds), c.promptIds)) fail("prompt token ids from messages differ from the reference");
      if (!same(m.r.ids, r.ids)) fail("messages path and promptIds path give different output");
      // greedy ids against the key, with the step 2 near-tie rule
      const want = trim(c.ids);
      let base = 0, got = trim(r.ids);
      for (;;) {
        const rest = want.slice(base);
        let i = 0;
        while (i < rest.length && i < got.length && got[i] === rest[i]) i++;
        if (i === rest.length && got.length === rest.length) break;
        const step = base + i;
        if (i >= got.length || i >= rest.length) { fail(`length differs at step ${step}`); break; }
        const top = c.top[step], at = top.find((t) => t[0] === got[i]);
        const regret = at ? top[0][1] - at[1] : Infinity;
        if (!(regret <= tol.greedy.maxRegret)) { fail(`step ${step}: token ${got[i]}, want ${rest[i]}, regret ${regret.toFixed(4)}`); break; }
        if (++ties > tol.greedy.maxTiesPerPrompt) { fail("too many near-tie divergences in one prompt"); break; }
        base = step + 1;
        if (base >= want.length) break;
        const next = await call({ promptIds: Uint32Array.from([...c.promptIds, ...want.slice(0, base)]),
          maxTokens: c.maxTokens - base, ignoreEos: c.ignoreEos });
        got = trim(next.r.ids);
      }
      if (!ties && !failures.length && r.text !== c.text) fail("text differs although token ids match (decode bug)");
      const have = await engine.logits(Uint32Array.from(c.promptIds));
      const key = await logitsOf(c.name);
      if (have.length !== key.length) throw new Error(`logits length ${have.length}, want ${key.length}`);
      const n = key.length;
      const top = Array.from(key.keys()).sort((a, b) => key[b] - key[a]).slice(0, 50);
      let se = 0, ma = 0, mb = 0;
      for (let i = 0; i < n; i++) { se += (have[i] - key[i]) ** 2; ma += have[i]; mb += key[i]; }
      ma /= n; mb /= n;
      let ab = 0, aa = 0, bb = 0;
      for (let i = 0; i < n; i++) { const x = have[i] - ma, y = key[i] - mb; ab += x * y; aa += x * x; bb += y * y; }
      const v = { top50MaxAbs: Math.max(...top.map((i) => Math.abs(have[i] - key[i]))), rmse: Math.sqrt(se / n), pearson: ab / Math.sqrt(aa * bb) };
      const ok = v.top50MaxAbs <= tol.logits.top50MaxAbsDiff && v.rmse <= tol.logits.rmseAllVocab && v.pearson >= tol.logits.minPearsonAllVocab;
      logits = { ok, ...v };
    } catch (e) {
      fail("threw: " + (e?.message || e));
    }
    return { name: c.name, split: c.split, ok: failures.length === 0, failures, ties, logits };
  }

  const out = { size, loaded: false, results: [], portable: [], tokens: {}, maxTiesTotal: tol.greedy.maxTiesTotal };
  let engine;
  try {
    engine = await load(args);
  } catch (e) {
    out.error = String(e?.message || e);
    return out;
  }
  out.loaded = true;
  for (const c of ref.cases) out.results.push(await checkCase(engine, c));

  for (const split of ["dev", "heldout"]) {
    const bad = [];
    for (const t of tokens[split]) {
      try {
        const r = await engine.generate({ messages: [{ role: "user", content: t.text }], maxTokens: 0 });
        if (!same(Array.from(r.promptIds), t.chat)) bad.push(t.text);
      } catch (e) {
        bad.push(t.text);
      }
    }
    out.tokens[split] = { ok: tokens[split].length - bad.length, total: tokens[split].length, first: split === "dev" ? bad.slice(0, 5) : [] };
  }
  engine.unload();

  // The kernels for GPUs without subgroups or shader-f16 must give the same answers.
  const plain = await load({ ...args, subgroups: false, f16: false });
  for (const name of ["capital", "multi-turn", "long-multi"]) out.portable.push(await checkCase(plain, ref.cases.find((c) => c.name === name)));
  plain.unload();
  return out;
}

// Load time, time to first token and decode speed of a SmolLM2 file. Reported, never a pass mark.
export async function speed({ loadArgs }) {
  const { load } = await import("/repo/pulse-wasm/js/pulse.js");
  const loads = [], ttft = [], tps = [];
  let gpuBytes = 0, engine;
  const messages = [{ role: "user", content: "Tell me about the history of lighthouses and how their lamps were improved over time." }];
  for (let i = 0; i < 3; i++) {
    engine?.unload();
    engine = await load({ ...loadArgs, cacheWeights: false, reuseKv: false });
    loads.push(engine.info().loadMs);
  }
  gpuBytes = engine.info().gpuBytes;
  for (let i = 0; i < 6; i++) {
    const r = await engine.generate({ messages, maxTokens: 64, ignoreEos: true, temperature: 0 });
    if (i) { ttft.push(r.stats.ttftMs); tps.push(r.stats.decodeTokensPerSec); }
  }
  const promptTokens = (await engine.generate({ messages, maxTokens: 0 })).promptIds.length;
  engine.unload();
  return { loadMs: median(loads), ttftMs: median(ttft), tokensPerSec: median(tps), gpuBytes, promptTokens };
}

export async function qwen({ modelUrl, base, current, fault }) {
  const ref = await getJson("/repo/tests/locked/step2/golden/reference.json");
  const tokens = JSON.parse(new TextDecoder().decode(await gunzip(`${HERE}/golden/tokens.json.gz`)));
  const open = async (side) => (await import(side.engineUrl)).load({
    wasmUrl: side.wasmUrl, kernelsUrl: side.kernelsUrl, modelUrl, cacheWeights: false, reuseKv: false });
  const a = await open(base), b = await open(current);
  const differ = [];
  let checked = 0;
  for (const c of ref.cases) {
    const request = { messages: c.messages, maxTokens: c.maxTokens, ignoreEos: c.ignoreEos, temperature: 0 };
    const x = await a.generate(request), y = await b.generate(request);
    const lx = await a.logits(x.promptIds), ly = await b.logits(x.promptIds);
    if (fault === "qwen-logits") new Uint32Array(ly.buffer)[7] ^= 1;
    checked++;
    if (!same(x.promptIds, y.promptIds) || !same(x.ids, y.ids) || x.text !== y.text || x.finishReason !== y.finishReason ||
        !same(new Uint32Array(lx.buffer), new Uint32Array(ly.buffer))) differ.push(c.name);
  }
  for (const split of ["dev", "heldout"]) {
    let bad = 0;
    for (const t of tokens[split]) {
      const request = { messages: [{ role: "user", content: t.text }], maxTokens: 0 };
      const x = await a.generate(request), y = await b.generate(request);
      checked++;
      if (!same(x.promptIds, y.promptIds)) bad++;
    }
    if (bad) differ.push(`${bad} ${split} texts tokenize differently`);
  }

  // Paired speed: the same long prompt, alternating which engine goes first.
  const prompt = Uint32Array.from(ref.cases.flatMap((c) => c.promptIds).slice(0, 400));
  const request = { promptIds: prompt, maxTokens: 64, ignoreEos: true, temperature: 0 };
  const time = async (engine) => {
    const r = await engine.generate(request);
    return { total: r.stats.prefillMs + r.stats.decodeMs, prefill: r.stats.prefillMs, decode: r.stats.decodeMs };
  };
  for (let i = 0; i < 3; i++) { await time(a); await time(b); }
  const pairs = [];
  for (let i = 0; i < 15; i++) {
    const first = await time(i % 2 ? b : a), second = await time(i % 2 ? a : b);
    const [x, y] = i % 2 ? [second, first] : [first, second];
    pairs.push({ total: y.total / x.total, prefill: y.prefill / x.prefill, decode: y.decode / x.decode, baseMs: x.total, currentMs: y.total });
  }
  a.unload();
  b.unload();
  const of = (key) => median(pairs.map((p) => p[key]));
  return { checked, differ, ratio: of("total"), prefillRatio: of("prefill"), decodeRatio: of("decode"),
    baseMs: of("baseMs"), currentMs: of("currentMs"), pairs };
}
