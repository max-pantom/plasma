// The one protocol and the one clock for every tool: performance.now() on the page.
//   ttftMs        generate call (messages in) -> first token callback
//   decodeTps     (newTokens - 1) / (last token callback - first token callback)
//   prefillTps    promptTokens / ttft
//   loadMs        load() call -> resolved          readyMs  load() call -> first token of a first request
const adapters = {
  webllm: () => import("./adapters/webllm.js"),
  transformersjs: () => import("./adapters/transformersjs.js"),
  plasma: () => import("./adapters/plasma.js"),
  mock: () => import("./adapters/plasma.js"),
};

export async function session(tool, { engine } = {}) {
  const mod = await adapters[tool]();
  const workloads = await (await fetch("/repo/bench/step2/workloads.json")).json();
  const t0 = performance.now();
  const t = await mod.load({ engineUrl: engine || (tool === "mock" ? "/repo/bench/step2/mock/pulse-mock.js" : null) });
  const loadMs = performance.now() - t0;

  async function measure(w, maxTokens = w.maxTokens) {
    const times = [];
    const start = performance.now();
    const r = await t.generate({ messages: w.messages, maxTokens }, () => times.push(performance.now()));
    const end = performance.now();
    if (r.newTokens !== maxTokens) throw new Error(`${tool} ${w.name}: generated ${r.newTokens} tokens, forced length is ${maxTokens}`);
    if (r.promptTokens !== w.promptIds.length) throw new Error(`${tool} ${w.name}: ${r.promptTokens} prompt tokens, want ${w.promptIds.length}`);
    if (!times.length) throw new Error(`${tool} ${w.name}: no token callbacks`);
    const ttftMs = times[0] - start;
    const span = times[times.length - 1] - times[0];
    return { workload: w.name, ttftMs, totalMs: end - start, callbacks: times.length, promptTokens: r.promptTokens, newTokens: r.newTokens,
      decodeTps: maxTokens > 1 ? ((maxTokens - 1) * 1000) / span : null, prefillTps: (r.promptTokens * 1000) / ttftMs, self: r.self, text: r.text };
  }

  await measure(workloads[0], 1);
  const readyMs = performance.now() - t0;
  // A tool that answers this wrongly is computing something else, and its speed means nothing.
  let sanity = null;
  if (tool !== "mock") {
    const r = await t.generate({ messages: [{ role: "system", content: "You are a helpful assistant." },
      { role: "user", content: "What is the capital of France?" }], maxTokens: 12 }, () => {});
    sanity = r.text;
    if (!/Paris/.test(sanity)) throw new Error(`${tool}: broken output, "What is the capital of France?" -> ${JSON.stringify(sanity)}`);
  }

  return { tool, loadMs, readyMs, sanity, info: t.info, workloads, measure, unload: () => t.unload?.() };
}

export async function speeds(s, { runs = 5, say = () => {} } = {}) {
  for (const w of s.workloads) { await s.measure(w); say(`warm-up ${w.name}`); }
  const samples = [];
  for (let i = 0; i < runs; i++) // round-robin, so drift hits every workload alike
    for (const w of s.workloads) {
      samples.push(await s.measure(w));
      say(`run ${i + 1}/${runs} ${w.name}: ${samples.at(-1).decodeTps.toFixed(1)} tok/s, ttft ${samples.at(-1).ttftMs.toFixed(0)} ms`);
    }
  return samples;
}

export async function run(tool, opts = {}) {
  const s = await session(tool, opts);
  opts.say?.(`loaded in ${s.loadMs.toFixed(0)} ms`);
  const samples = await speeds(s, opts);
  const out = { tool, userAgent: navigator.userAgent, loadMs: s.loadMs, readyMs: s.readyMs, info: s.info, samples };
  await s.unload();
  return out;
}
