// Runs inside the browser: drives the engine through the contract API and checks it against golden/.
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

const same = (a, b) => a.length === b.length && a.every((x, i) => x === b[i]);

export async function run({ engineUrl, loadArgs }) {
  const here = "/repo/tests/locked/step2";
  const ref = await (await fetch(`${here}/golden/reference.json`)).json();
  const tol = await (await fetch(`${here}/tolerance.json`)).json();
  const eog = new Set(ref.meta.eogIds);
  const trim = (ids) => (ids.length && eog.has(ids[ids.length - 1]) ? ids.slice(0, -1) : ids);
  const { load } = await import(engineUrl);
  const engine = await load(loadArgs);
  const results = [];
  let tiesTotal = 0;

  async function call(args) {
    const seen = { ids: [], text: "" };
    const r = await engine.generate({ temperature: 0, ...args, onToken: (t) => (seen.ids.push(t.id), (seen.text += t.text)) });
    r.ids = Array.from(r.ids);
    return { r, seen };
  }

  for (const c of ref.cases) {
    const failures = [], ties = [];
    const fail = (m) => failures.push(m);
    try {
      const args = { promptIds: Uint32Array.from(c.promptIds), maxTokens: c.maxTokens, ignoreEos: c.ignoreEos };
      const { r, seen } = await call(args);
      // streaming and result shape
      if (!same(seen.ids, r.ids)) fail("onToken ids differ from result ids");
      if (seen.text !== r.text) fail("concatenated onToken text differs from result text");
      if (r.finishReason !== c.finishReason) fail(`finishReason ${r.finishReason}, want ${c.finishReason}`);
      if (r.stats.promptTokens !== c.promptIds.length) fail(`stats.promptTokens ${r.stats.promptTokens}, want ${c.promptIds.length}`);
      if (r.stats.newTokens !== r.ids.length) fail("stats.newTokens differs from ids.length");

      // messages path: the engine's own chat template and tokenizer must give the reference ids
      const m = await call({ messages: c.messages, maxTokens: c.maxTokens, ignoreEos: c.ignoreEos });
      if (!m.r.promptIds) fail("result.promptIds missing: the engine's prompt token ids cannot be checked");
      else if (!same(Array.from(m.r.promptIds), c.promptIds)) fail("prompt token ids from messages differ from the reference tokenizer + chat template");
      if (m.r.stats.promptTokens !== c.promptIds.length) fail("messages path: wrong prompt token count");
      if (!same(m.r.ids, r.ids)) fail("messages path and promptIds path give different output");

      // greedy ids against the primary reference
      const want = trim(c.ids);
      let base = 0, got = trim(r.ids), text = r.text;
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
        ties.push({ step, got: got[i], want: rest[i], regret: +regret.toFixed(5) });
        tiesTotal++;
        if (ties.length > tol.greedy.maxTiesPerPrompt) { fail("too many near-tie divergences in one prompt"); break; }
        base = step + 1;
        if (base >= want.length) break;
        const next = await call({ promptIds: Uint32Array.from([...c.promptIds, ...want.slice(0, base)]),
          maxTokens: c.maxTokens - base, ignoreEos: c.ignoreEos });
        got = trim(next.r.ids);
      }
      if (!ties.length && !failures.length && text !== c.text) fail("text differs although token ids match (decode bug)");
    } catch (e) {
      fail("threw: " + (e?.message || e));
    }

    let logits = null;
    if (c.logits) {
      try {
        if (!engine.logits) throw new Error("engine.logits(promptIds) missing");
        const got = await engine.logits(Uint32Array.from(c.promptIds));
        const want = f16ToF32(await gunzip(`${here}/golden/logits/${c.name}.primary.f16.gz`));
        if (got.length !== want.length) throw new Error(`logits length ${got.length}, want ${want.length}`);
        const top = Array.from(want.keys()).sort((a, b) => want[b] - want[a]).slice(0, 50);
        const n = want.length;
        let se = 0, ma = 0, mb = 0;
        for (let i = 0; i < n; i++) { se += (got[i] - want[i]) ** 2; ma += got[i]; mb += want[i]; }
        ma /= n; mb /= n;
        let ab = 0, aa = 0, bb = 0;
        for (let i = 0; i < n; i++) { const x = got[i] - ma, y = want[i] - mb; ab += x * y; aa += x * x; bb += y * y; }
        const m = { top50MaxAbs: Math.max(...top.map((i) => Math.abs(got[i] - want[i]))), rmse: Math.sqrt(se / n), pearson: ab / Math.sqrt(aa * bb) };
        const ok = m.top50MaxAbs <= tol.logits.top50MaxAbsDiff && m.rmse <= tol.logits.rmseAllVocab && m.pearson >= tol.logits.minPearsonAllVocab;
        logits = { ok, ...m };
      } catch (e) {
        logits = { ok: false, error: String(e?.message || e) };
      }
    }
    results.push({ name: c.name, split: c.split, ok: failures.length === 0, failures, ties, logits });
  }

  // behaviour checks: stop button, and seeded sampling repeats itself
  const extra = [];
  const long = ref.cases.find((c) => c.name === "chat-basic");
  const prompt = Uint32Array.from(long.promptIds);
  try {
    const ac = new AbortController();
    let n = 0;
    const r = await engine.generate({ promptIds: prompt, maxTokens: 48, temperature: 0, ignoreEos: true, signal: ac.signal,
      onToken: () => ++n === 3 && ac.abort() });
    extra.push({ name: "abort", ok: r.finishReason === "abort" && r.ids.length >= 3 && r.ids.length <= 5 });
    const s = { promptIds: prompt, maxTokens: 24, temperature: 0.8, topP: 0.9, seed: 1234, ignoreEos: true };
    const a = await engine.generate(s), b = await engine.generate(s);
    extra.push({ name: "seeded-sampling-repeats", ok: same(Array.from(a.ids), Array.from(b.ids)) && a.ids.length === 24 });
    const g = await engine.generate({ promptIds: prompt, maxTokens: 24, temperature: 0, ignoreEos: true });
    extra.push({ name: "greedy-after-sampling-unchanged",
      ok: same(Array.from(g.ids), long.ids.slice(0, 24)) || results.find((x) => x.name === "chat-basic").ties.length > 0 });
  } catch (e) {
    extra.push({ name: "behaviour", ok: false, error: String(e?.message || e) });
  }

  const info = engine.info();
  await engine.unload();
  return { results, extra, tiesTotal, maxTiesTotal: tol.greedy.maxTiesTotal, info };
}
