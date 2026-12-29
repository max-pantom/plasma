// Runs in the browser. R = reuse off (the fresh computation), C = default load (memory reuse on, saving off).
const WEIGHTS = "plasma-pulse-weights-v1";
const SLACK = 128; // reuse may be rounded down by up to one prefill batch
const TOL = { regret: 0.05, logits: 0.04, ties: 2, tiesTotal: 8 };
const sleep = (ms) => new Promise((ok) => setTimeout(ok, ms));
const argmax = (l) => l.reduce((a, x, i) => (x > l[a] ? i : a), 0);
const lcp = (a, b) => { let i = 0; while (i < a.length && i < b.length && a[i] === b[i]) i++; return i; };
const u32 = (a) => Uint32Array.from(a);
const stat = (l) => { const s = [...l].sort((a, b) => a - b); return { median: +s[s.length >> 1].toFixed(1), min: +s[0].toFixed(1), max: +s.at(-1).toFixed(1), n: s.length }; };

// One generate(), timed from outside: wall clock until the first onToken.
async function run(engine, ids, opts = {}) {
  const out = [];
  let ttft;
  const { onToken, ...rest } = opts;
  const t = performance.now();
  const r = await engine.generate({ promptIds: u32(ids), maxTokens: 8, temperature: 0, ignoreEos: true, ...rest,
    onToken: (x) => { ttft ??= performance.now() - t; out.push(x.id); onToken?.(x, out.length); } });
  return { ids: Array.from(r.ids), emitted: out, reused: r.stats.reusedTokens, promptTokens: r.stats.promptTokens,
    ttft: ttft ?? performance.now() - t, finish: r.finishReason, text: r.text, prompt: Array.from(r.promptIds) };
}

// ---- storage ----
const eachFile = async (dir, f) => { for await (const [name, h] of dir.entries()) h.kind === "file" ? await f(dir, h, name) : await eachFile(h, f); };
const idb = (req) => new Promise((ok, no) => { req.onsuccess = () => ok(req.result); req.onerror = () => no(req.error); });
const sizeOf = (v) => v == null ? 0 : v instanceof Blob ? v.size : ArrayBuffer.isView(v) || v instanceof ArrayBuffer ? v.byteLength
  : typeof v === "string" ? v.length : typeof v === "object" ? Object.values(v).reduce((s, x) => s + sizeOf(x), 0) : 8;

// Everything this origin stores, except the model weights under their own keys.
async function inventory(modelUrls) {
  const weights = new Set(modelUrls.flatMap((m) => { const a = new URL(m, location.href), b = new URL(a); b.searchParams.set("pulse-weights", "tied"); return [a.href, b.href]; }));
  const items = [];
  for (const name of await caches.keys()) {
    const cache = await caches.open(name);
    for (const req of await cache.keys()) {
      if (name === WEIGHTS && weights.has(req.url)) continue;
      items.push({ where: `cache:${name}`, bytes: (await (await cache.match(req)).blob()).size });
    }
  }
  for (const { name } of await indexedDB.databases()) {
    const db = await idb(indexedDB.open(name));
    for (const store of db.objectStoreNames)
      for (const v of await idb(db.transaction(store).objectStore(store).getAll())) items.push({ where: `idb:${name}/${store}`, bytes: sizeOf(v) });
    db.close();
  }
  await eachFile(await navigator.storage.getDirectory(), async (_, h, n) => items.push({ where: `opfs:${n}`, bytes: (await h.getFile()).size }));
  for (const [where, s] of [["localStorage", localStorage], ["sessionStorage", sessionStorage]])
    for (let i = 0; i < s.length; i++) items.push({ where, bytes: s.getItem(s.key(i)).length });
  if (document.cookie) items.push({ where: "cookie", bytes: document.cookie.length });
  return { items, bytes: items.reduce((s, x) => s + x.bytes, 0) };
}

// Damage every stored binary of 1 KiB or more: flip bytes in its second half (headers stay intact), or cut it in half.
export async function tamper({ how, modelUrls }) {
  let touched = 0;
  const hurt = (bytes) => {
    touched++;
    if (how === "truncate") return bytes.slice(0, bytes.length >> 1);
    const out = bytes.slice();
    for (let i = out.length >> 1; i < out.length; i += 251) out[i] ^= 0x5a;
    return out;
  };
  const walk = async (v) => {
    if (v instanceof Blob) return v.size >= 1024 ? new Blob([hurt(new Uint8Array(await v.arrayBuffer()))], { type: v.type }) : v;
    if (v instanceof ArrayBuffer) return v.byteLength >= 1024 ? hurt(new Uint8Array(v)).buffer : v;
    if (ArrayBuffer.isView(v)) return v.byteLength >= 1024 ? new v.constructor(hurt(new Uint8Array(v.buffer, v.byteOffset, v.byteLength).slice()).buffer.slice(0, how === "truncate" ? (v.byteLength >> 1) - (v.byteLength >> 1) % v.BYTES_PER_ELEMENT : v.byteLength)) : v;
    if (Array.isArray(v)) return Promise.all(v.map(walk));
    if (v && Object.getPrototypeOf(v) === Object.prototype) { const o = {}; for (const k in v) o[k] = await walk(v[k]); return o; }
    return v;
  };
  const weights = new Set(modelUrls.flatMap((m) => { const a = new URL(m, location.href), b = new URL(a); b.searchParams.set("pulse-weights", "tied"); return [a.href, b.href]; }));
  for (const name of await caches.keys()) {
    const cache = await caches.open(name);
    for (const req of await cache.keys()) {
      if (name === WEIGHTS && weights.has(req.url)) continue;
      const res = await cache.match(req), bytes = new Uint8Array(await res.arrayBuffer());
      if (bytes.length >= 1024) await cache.put(req, new Response(hurt(bytes), { headers: res.headers }));
    }
  }
  for (const { name } of await indexedDB.databases()) {
    const db = await idb(indexedDB.open(name));
    for (const s of db.objectStoreNames) {
      const read = db.transaction(s).objectStore(s);
      const [keys, values] = await Promise.all([idb(read.getAllKeys()), idb(read.getAll())]);
      const next = await Promise.all(values.map(walk));
      const write = db.transaction(s, "readwrite").objectStore(s);
      await Promise.all(next.map((v, i) => idb(write.keyPath === null ? write.put(v, keys[i]) : write.put(v))));
    }
    db.close();
  }
  await eachFile(await navigator.storage.getDirectory(), async (_, h) => {
    const bytes = new Uint8Array(await (await h.getFile()).arrayBuffer());
    if (bytes.length < 1024) return;
    const w = await h.createWritable();
    await w.write(hurt(bytes));
    await w.close();
  });
  return touched;
}

// ---- one fresh page for the saving checks ----
export async function session({ engineUrl, loadArgs, opts, calls, modelUrls, clear }) {
  const out = { results: [] };
  try {
    const mod = await import(engineUrl);
    if (clear) await mod.clearSavedKv?.();
    const t = performance.now();
    const engine = await mod.load({ ...loadArgs, ...opts });
    out.loadMs = performance.now() - t;
    for (const c of calls) {
      const r = await run(engine, c.ids, { maxTokens: c.maxTokens ?? 1 });
      await engine.kvSaved?.();
      let ok = r.emitted[0] === c.expect && r.promptTokens === c.ids.length;
      if (!ok && r.promptTokens === c.ids.length) {
        const l = await engine.logits(u32(c.ids));
        ok = l[argmax(l)] - l[r.emitted[0]] <= TOL.regret;
      }
      out.results.push({ ok, reused: r.reused, ttft: r.ttft, bytes: await mod.savedKvBytes?.(), stored: (await inventory(modelUrls)).bytes });
    }
    engine.unload();
  } catch (e) { out.error = String(e?.message || e); }
  return out;
}

export async function clearSaved({ engineUrl, modelUrls }) {
  const mod = await import(engineUrl);
  await mod.clearSavedKv();
  return { bytes: await mod.savedKvBytes(), stored: (await inventory(modelUrls)).bytes };
}

// ---- main page: equivalence, memory features, timings ----
export async function main({ engineUrl, loadArgs, rounds, only }) {
  const mod = await import(engineUrl);
  const R = await mod.load({ ...loadArgs, reuseKv: false });
  const C = await mod.load({ ...loadArgs });
  const violations = [];
  const seen = []; // every sequence C has run: the upper bound for reusedTokens
  const offReused = [];

  const honest = (where, ids, r) => {
    const bound = Math.min(ids.length - 1, seen.reduce((m, s) => Math.max(m, lcp(s, ids)), 0));
    if (r.promptTokens !== ids.length) violations.push(`${where}: stats.promptTokens ${r.promptTokens}, prompt has ${ids.length}`);
    if (r.reused !== undefined && !(Number.isInteger(r.reused) && r.reused >= 0 && r.reused <= bound))
      violations.push(`${where}: reusedTokens ${r.reused}, true common prefix allows ${bound}`);
  };
  async function c(ids, opts, where = "call") {
    let r;
    const got = [];
    try {
      r = await run(C, ids, { ...opts, onToken: (x, n) => { got.push(x.id); opts?.onToken?.(x, n); } });
    } catch (e) { seen.push([...ids, ...got]); throw e; }
    honest(where, ids, r);
    seen.push([...ids, ...r.ids]);
    return r;
  }
  const cLogits = async (ids, opts) => { const l = await C.logits(u32(ids), opts); seen.push([...ids]); return l; };
  async function off(ids, opts) { const r = await run(R, ids, opts); offReused.push(r.reused); return r; }
  const tok = async (messages) => Array.from((await R.generate({ messages, maxTokens: 0 })).promptIds);

  // token pool from the corpus; prompt(k, n) starts with a token no other k uses
  const wiki = await (await fetch("/repo/bench/corpus/cases/text/wikitext_slice.txt")).text();
  let pool = [];
  for (let at = 0; at < wiki.length && pool.length < 16000; at += 6000) pool = pool.concat(await tok([{ role: "user", content: wiki.slice(at, at + 6000) }]));
  const slice = (at, n) => pool.slice(at % (pool.length - n), at % (pool.length - n) + n);
  const prompt = (k, n) => [2000 + k, ...slice(k * 797, n - 1)];
  const unrelated = (k, n = 24) => prompt(k, n);

  // ---- references ----
  const refs = new Map();
  const refLogits = async (ids) => {
    const key = "L" + ids.join();
    if (!refs.has(key)) refs.set(key, await R.logits(u32(ids)));
    return refs.get(key);
  };
  const refRun = async (ids, opts) => {
    if (opts.maxTokens === 1 && !opts.temperature) return { ids: [argmax(await refLogits(ids))] };
    const key = JSON.stringify(opts) + ids.join();
    if (!refs.has(key)) refs.set(key, await off(ids, opts));
    return refs.get(key);
  };
  let tiesTotal = 0;
  // greedy ids identical, or a near-tie by the step 2 rule (then force the reference token and continue)
  async function sameIds(ids, got, max, where) {
    const want = (await refRun(ids, { maxTokens: max })).ids;
    let base = 0, ties = 0;
    while (base < want.length) {
      let i = 0;
      while (base + i < want.length && got[i] === want[base + i]) i++;
      if (base + i === want.length && got.length === i) return null;
      const step = base + i;
      if (i >= got.length || step >= want.length) return `output length differs at step ${step}`;
      const l = await refLogits([...ids, ...want.slice(0, step)]);
      const regret = l[want[step]] - l[got[i]];
      if (!(regret <= TOL.regret)) return `step ${step}: token ${got[i]}, want ${want[step]}, regret ${regret.toFixed(3)}`;
      if (++ties > TOL.ties || ++tiesTotal > TOL.tiesTotal) return "too many near-ties";
      base = step + 1;
      if (base < want.length) got = (await c([...ids, ...want.slice(0, base)], { maxTokens: max - base }, where)).ids;
    }
    return null;
  }
  const worstDiff = (a, b) => a.length !== b.length ? Infinity : a.reduce((m, x, i) => Math.max(m, Math.abs(x - b[i])) , 0);

  // ---- equivalence cases: make(v) -> { prime(), ids }. v gives the logits half its own prompt where needed. ----
  const cases = [];
  const add = (name, make, extra = {}) => cases.push({ name, make, split: "dev", max: 8, ...extra });
  const T = (k, n = 300) => prompt(k, n);
  const after = (first, ids) => ({ ids, prime: () => c(first, {}, "prime") });
  add("exact-repeat", () => after(T(1), T(1)), { stay: true });
  add("extension", () => after(T(2), [...T(2), ...slice(9000, 60)]));
  const chat = (second) => [
    { role: "system", content: "You are a helpful assistant." },
    { role: "user", content: wiki.slice(20000, 20300) }, { role: "assistant", content: "That passage is about history." },
    { role: "user", content: second }, { role: "assistant", content: "Here is a short answer." },
    { role: "user", content: "Now summarise everything in one sentence." }];
  const before = await tok(chat("Which people are mentioned in it?")), edited = await tok(chat("Which places are mentioned in it?"));
  add("edited-earlier-message", () => after(before, edited));
  add("strict-prefix", () => after(T(3, 500), T(3, 500).slice(0, 220)));
  add("one-token-of-cached", () => after(T(4), T(4).slice(0, 1)));
  add("one-token-other", () => after(T(5), [2900]));
  add("one-token-repeat", () => after([2901], [2901]), { stay: true });
  add("abort-during-prefill", (v) => {
    const ids = T(6 + 40 * v, 900);
    return { ids, prime: async () => {
      const ac = new AbortController();
      setTimeout(() => ac.abort(), 90);
      const r = await c(ids, { signal: ac.signal }, "abort-prefill");
      if (r.finish !== "abort" || r.ids.length) throw Error("abort did not land during prefill");
    } };
  });
  const aborted = async (ids) => {
    const ac = new AbortController();
    const r = await c(ids, { maxTokens: 24, signal: ac.signal, onToken: (_, n) => n === 5 && ac.abort() }, "abort-decode");
    if (r.finish !== "abort") throw Error("abort did not land during decode");
    return r.ids;
  };
  add("abort-during-decode-repeat", () => ({ ids: T(7), prime: () => aborted(T(7)) }));
  // The target continues into the part the aborted run decoded, then leaves it.
  const shared = await off(T(8), { maxTokens: 24 });
  add("abort-during-decode-extend", () => ({ ids: [...T(8), ...shared.ids.slice(0, 3), ...slice(9500, 20)], prime: () => aborted(T(8)) }));
  const thrown = await off(T(9), { maxTokens: 24 });
  add("onToken-exception", () => ({ ids: [...T(9), ...thrown.ids.slice(0, 7), ...slice(9700, 20)], prime: async () => {
    let caught = false;
    await c(T(9), { maxTokens: 24, onToken: (_, n) => { if (n === 5) throw Error("boom"); } }, "throw").catch(() => (caught = true));
    if (!caught) throw Error("onToken exception was swallowed");
  } }));
  add("after-logits", () => ({ ids: [...T(10), ...slice(9900, 30)], prime: async () => { await c(T(10)); await cLogits(T(11, 400)); } }));
  add("after-logits-shared-start", () => ({ ids: T(12), prime: async () => { await c(T(12)); await cLogits([...T(12).slice(0, 100), ...slice(10100, 300)]); } }));
  add("after-debugLogits", () => ({ ids: T(13), prime: async () => { await c(T(13)); await C.debugLogits(u32(T(14, 400))); seen.push(T(14, 400)); } }));
  for (const [e, k] of [[127, 15], [128, 16], [129, 17]]) {
    const base = T(k), tail = slice(10500 + e, 40);
    tail[0] = base[e] === 2902 ? 2903 : 2902;
    add(`common-prefix-${e}`, () => after(base, [...base.slice(0, e), ...tail]));
  }
  add("near-context-limit", () => after(T(18, 4000), T(18, 4080)), { max: 16, again: true });

  const held = (await (await fetch("/repo/bench/pulse-kv/heldout.json")).json()).cases;
  for (let i = 0; i < held.length; i++) {
    const h = held[i];
    const first = [{ role: "user", content: h.first }];
    const next = [...first, { role: "assistant", content: h.reply }, { role: "user", content: h.second }];
    const a = await tok(first), b = await tok(next);
    add(`heldout-${i}`, () => after(a, b), { split: "heldout" });
  }

  const results = [];
  const features = {};
  if (only !== "features") {
    // Anchor: R is the engine under test too, so tie both engines to the step 2 golden outputs (made without Pulse).
    const gold = await (await fetch("/repo/tests/locked/step2/golden/reference.json")).json();
    const failures = [];
    for (const g of gold.cases.filter((x) => x.logits && x.ids.length >= 8).slice(0, 2)) {
      try {
        const bytes = new Uint8Array(await new Response((await fetch(`/repo/tests/locked/step2/golden/logits/${g.name}.primary.f16.gz`)).body.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer());
        const half = new DataView(bytes.buffer);
        const want = Float32Array.from({ length: bytes.length / 2 }, (_, i) => {
          const h = half.getUint16(i * 2, true), e = (h >> 10) & 31, m = h & 1023;
          return (h & 0x8000 ? -1 : 1) * (e ? (1024 + m) * 2 ** (e - 25) : m * 2 ** -24);
        });
        for (const [who, got, ids] of [["reuse-off", await R.logits(u32(g.promptIds)), (await off(g.promptIds)).ids],
          ["default", await cLogits(g.promptIds), (await c(g.promptIds, {}, "anchor")).ids]]) {
          // step 2 tolerance over the 50 largest reference logits, and the same greedy ids
          const top = Array.from(want.keys()).sort((a, b) => want[b] - want[a]).slice(0, 50);
          const d = got.length === want.length ? Math.max(...top.map((i) => Math.abs(got[i] - want[i]))) : Infinity;
          if (!(d <= 0.1)) failures.push(`${who} ${g.name}: logits differ from golden by ${d.toFixed(3)}`);
          if (ids.join() !== g.ids.slice(0, 8).join()) failures.push(`${who} ${g.name}: greedy ids differ from golden`);
        }
      } catch (e) { failures.push(`${g.name}: ${e?.message || e}`); }
    }
    results.push({ name: "anchor-step2-golden", split: "dev", failures });

    for (const k of cases) {
      const failures = [];
      try {
        let x = k.make(0);
        await x.prime();
        const r = await c(x.ids, { maxTokens: k.max }, k.name);
        let bad = await sameIds(x.ids, r.ids, k.max, k.name);
        if (bad) failures.push(bad);
        if (k.again) { bad = await sameIds(x.ids, (await c(x.ids, { maxTokens: k.max }, k.name)).ids, k.max, k.name); if (bad) failures.push("again: " + bad); }
        if (!k.stay) { x = k.make(1); await x.prime(); }
        const d = worstDiff(await cLogits(x.ids, { reuse: true }), await refLogits(x.ids));
        if (!(d <= TOL.logits)) failures.push(`logits max |diff| ${d.toFixed(4)}`);
      } catch (e) { failures.push("threw: " + (e?.message || e)); }
      results.push({ name: k.name, split: k.split, failures });
    }
    // seeded sampling, three times in a row, against the fresh engine
    const s = { maxTokens: 16, temperature: 0.7, topK: 8, seed: 7 };
    try {
      const want = (await off(T(19), s)).ids.join(), failures = [];
      for (let i = 0; i < 3; i++) if ((await c(T(19), s, "seeded")).ids.join() !== want) failures.push(`run ${i} differs from the fresh engine`);
      results.push({ name: "seeded-sampling", split: "dev", failures });
    } catch (e) { results.push({ name: "seeded-sampling", split: "dev", failures: [String(e?.message || e)] }); }
  }

  // ---- memory features (reusedTokens has to be really useful, not only never too high) ----
  const reuses = (r, common) => r.reused !== undefined && r.reused >= common - SLACK && r.reused > 0;
  if (only !== "equivalence") {
    const P = T(20, 500);
    const feature = async (name, f) => { try { features[name] = Boolean(await f()); } catch (e) { features[name] = false; } };
    await feature("reuse-exact", async () => { await c(P); return reuses(await c(P), 499); });
    await feature("reuse-extension", async () => { await c(P); return reuses(await c([...P, ...slice(11000, 80)]), 500); });
    await feature("reuse-divergence", async () => { await c(P); return reuses(await c([...P.slice(0, 320), ...slice(11200, 180)]), 320); });
    await feature("reuse-shorter-prefix", async () => { await c(P); return reuses(await c(P.slice(0, 300)), 299); });
    await feature("reuse-chat", async () => {
      const m = [{ role: "user", content: wiki.slice(30000, 31500) }];
      const a = await c(await tok(m));
      m.push({ role: "assistant", content: a.text }, { role: "user", content: "Continue." });
      return reuses(await c(await tok(m)), a.prompt.length);
    });
    await feature("reuse-after-abort", async () => { const Q = T(21, 400); await aborted(Q); return reuses(await c(Q), 399); });
  }

  // ---- timings ----
  const timing = {};
  const checkFirst = async (where, ids, r) => {
    const l = await refLogits(ids);
    if (!(l[argmax(l)] - l[r.emitted[0]] <= TOL.regret)) violations.push(`${where}: wrong first token in a timed run`);
  };
  let chatFinal;
  if (!only) {
    for (const [n, k] of [[512, 22], [2000, 23], [3900, 24]]) {
      const P = T(k, n), ms = [];
      for (let i = 0; i <= rounds; i++) {
        const r = await c(P, { maxTokens: 4 }, `repeat${n}`);
        await checkFirst(`repeat${n}`, P, r);
        if (i) ms.push(r.ttft);
      }
      timing[`repeat${n}`] = stat(ms);
      if (n !== 2000) continue;
      const mixed = [];
      for (let i = 0; i < rounds; i++) {
        await c(unrelated(100 + i), { maxTokens: 8 }, "unrelated");
        const r = await c(P, { maxTokens: 4 }, "interleaved");
        await checkFirst("interleaved", P, r);
        mixed.push(r.ttft);
      }
      timing.repeat2000_interleaved = stat(mixed);
    }
    // growing chat: ~2000 tokens of history, then one short user turn per round
    const messages = [{ role: "system", content: "You are a helpful assistant." }];
    for (let at = 40000; (await tok(messages)).length < 1950; at += 700)
      messages.push({ role: "user", content: wiki.slice(at, at + 700) }, { role: "assistant", content: "Noted. Go on." });
    const ms = [];
    for (let i = 0; i <= rounds; i++) {
      messages.push({ role: "user", content: `Question ${i}: what was the last point?` });
      const ids = await tok(messages);
      const r = await c(ids, { maxTokens: 8, ignoreEos: false }, "chat");
      if (i) ms.push(r.ttft);
      messages.push({ role: "assistant", content: r.text });
      chatFinal = { ids, got: r.ids };
    }
    timing.chat = stat(ms);
    // control: brand-new prompts (distinct first token and text each round), C and R in turns
    const fresh = [], freshOff = [], used = new Set(seen.map((s) => s[0]));
    for (let i = 0; i <= rounds; i++) {
      const P = prompt(200 + i, 2000);
      if (used.has(P[0])) violations.push("control prompt is not new");
      used.add(P[0]);
      let a, b;
      if (i % 2) { b = await off(P, { maxTokens: 4 }); a = await c(P, { maxTokens: 4 }, "control"); }
      else { a = await c(P, { maxTokens: 4 }, "control"); b = await off(P, { maxTokens: 4 }); }
      if (a.reused > 0) violations.push("control prompt claims reuse");
      if (a.emitted[0] !== b.emitted[0]) await checkFirst("control", P, a);
      if (i) { fresh.push(a.ttft); freshOff.push(b.ttft); }
    }
    timing.new2000 = stat(fresh);
    timing.new2000_off = stat(freshOff);
  }
  if (chatFinal) {
    const bad = await sameIds(chatFinal.ids, chatFinal.got, 8, "chat-final");
    results.push({ name: "chat-after-rounds", split: "dev", failures: bad ? [bad] : [] });
  }

  // ---- saving off: nothing but the weights may be stored ----
  const modelUrls = [loadArgs.modelUrl];
  await C.kvSaved?.();
  await sleep(1500);
  const stored = await inventory(modelUrls);
  if (stored.items.length) violations.push(`saveKv off, but stored: ${JSON.stringify(stored.items.slice(0, 4))}`);
  if (only !== "equivalence") {
    features["reuse-off-is-0"] = offReused.length > 0 && offReused.every((x) => x === 0);
    features["save-off-writes-nothing"] = stored.items.length === 0;
  }
  if (offReused.some((x) => x > 0)) violations.push("reuseKv: false reported reused tokens");

  // prompts and fresh first tokens for the saving pages
  const disk = {};
  const sizes = { big: [30, 2000], p: [31, 300], a: [32, 200], b: [33, 200], d: [34, 200], e: [35, 200], q: [36, 300] };
  for (const [name, [k, n]] of Object.entries(sizes)) disk[name] = { ids: prompt(k, n), expect: (await off(prompt(k, n), { maxTokens: 1 })).emitted[0] };
  const ext = [...disk.p.ids, ...slice(12000, 60)];
  disk.ext = { ids: ext, expect: (await off(ext, { maxTokens: 1 })).emitted[0] };
  const info = C.info();
  C.unload(); R.unload();
  return { results, features, violations, timing, tiesTotal, disk, info };
}
