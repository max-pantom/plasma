// Horizontal bar charts. Every value comes from data/benchmarks.json; this file holds only
// which figures to show and how. Each group has its own scale, starting at zero.
const num = (n) => n.toLocaleString("en-US", { maximumFractionDigits: 2 });
const el = (tag, cls, text) => Object.assign(document.createElement(tag), cls ? { className: cls } : {}, text === undefined ? {} : { textContent: text });
const range = (values) => {
  const [a, b] = [Math.min(...values), Math.max(...values)];
  return { low: a, high: b, text: a === b ? num(a) : `${num(a)}–${num(b)}` };
};

/** A Pulse against WebLLM pair from one metric: single values, or the spread of two runs. */
function pair(m, unit, title, extra = {}) {
  const side = (key, single) => range(m.runs ? m.runs.map((r) => r[key]) : [single]);
  return {
    title, unit, better: m.lowerIsBetter ? "lower" : "higher",
    missed: /^missed/.test(m.result || "") ? m.result : "",
    rows: [
      { name: "Pulse", us: true, ...side("plasma", m.plasma) },
      { name: "WebLLM", ...side("rival", m.rivalValue) },
    ],
    ...extra,
  };
}

const speed = (M) => {
  const gen = (id, title) => pair(M.get(id), "tokens/s", title);
  return [gen("pulse.decode.p128", "Generation speed, 128-token prompt"), gen("pulse.decode.p512", "Generation speed, 512-token prompt")];
};

const CHARTS = {
  home: (M) => [pair(M.get("pulse.engine"), "MB", "Engine size"), pair(M.get("pulse.decode.p512"), "tokens/s", "Generation speed"), pair(M.get("pulse.memory"), "MB", "Peak memory")],
  pulse: (M) => [
    ...speed(M),
    pair(M.get("pulse.prefill.p128"), "tokens/s", "Prompt reading speed, 128 tokens"),
    pair(M.get("pulse.prefill.p512"), "tokens/s", "Prompt reading speed, 512 tokens"),
    pair(M.get("pulse.ttft.p128"), "ms", "Time to first token, 128-token prompt"),
    pair(M.get("pulse.memory"), "MB", "Peak memory"),
    pair(M.get("pulse.download"), "MB", "Model download size"),
    pair(M.get("pulse.engine"), "MB", "Engine code size, gzip"),
  ],
  // Cell in WebAssembly against the JavaScript tokenizers, one group per vocabulary.
  cellWasm: (M) => Object.entries(M.get("cell.wasmSpeed").perVocab).map(([vocab, v]) => ({
    title: vocab === "gpt2-json" ? "GPT-2 vocabulary" : vocab === "qwen2.5" ? "Qwen2.5 vocabulary" : `${vocab} vocabulary`,
    unit: "MB/s", better: "higher", badge: `${num(v.ratio)}× the next best`,
    rows: [
      { name: "Cell (WASM)", us: true, ...range([v.plasmaMBs]) },
      ...Object.entries(v.rivalsMBs).map(([name, mbs]) => ({ name: { "hf-js": "@huggingface/tokenizers", "tiktoken-wasm": "tiktoken (WASM)" }[name] || name, ...range([mbs]) })),
    ],
  })),
  cellNative: (M) => native(M.get("cell.native1T.mbs")),
  cellNativeAll: (M) => native(M.get("cell.nativeAll.mbs")),
  perplexity: (M) => [["wikitext2", "English (WikiText-2)"], ["python", "Python code (MBPP)"], ["spanish", "Spanish (FLORES)"], ["chinese", "Chinese (FLORES)"]]
    .map(([k, name]) => pair(M.get("pulse.quality.ppl." + k), "perplexity", name)),
  nextWord: (M) => [["wikitext2", "English (WikiText-2)"], ["python", "Python code (MBPP)"], ["spanish", "Spanish (FLORES)"], ["chinese", "Chinese (FLORES)"]]
    .map(([k, name]) => pair(M.get("pulse.quality.top1." + k), "%", name)),
  kv: (M) => ["kv.repeat2000", "kv.repeat3900", "kv.chat", "kv.disk2000"].map((id) => {
    const m = M.get(id);
    return {
      title: m.label, unit: "ms to first token", better: "lower",
      rows: [{ name: "Without reuse", ...range([m.before]) }, { name: "With reuse", us: true, ...range([m.after]) }],
    };
  }),
  dispatch: (M) => {
    const m = M.get("vein.spike");
    return [{ title: "Time for 1,000 GPU dispatches", unit: "ms", better: "lower",
      rows: [{ name: "One submission each", ...range([m.perCallSubmissions]) }, { name: "One recorded list", us: true, ...range([m.oneList]) }] }];
  },
};

function native(m) {
  return Object.entries(m.perVocab).map(([vocab, v]) => ({
    title: vocab, unit: "MB/s", better: "higher", missed: v.plasma < v.rival * 1.5 ? "missed the 1.5× target" : "",
    rows: [{ name: "Cell (native)", us: true, ...range([v.plasma]) }, { name: "HF tokenizers", ...range([v.rival]) }],
  }));
}

/* Bars grow and their numbers count up the first time a group is on screen. */
const still = matchMedia("(prefers-reduced-motion: reduce)");
const seen = new IntersectionObserver((entries) => {
  for (const e of entries) {
    if (!e.isIntersecting) continue;
    seen.unobserve(e.target);
    e.target.classList.add("on");
    if (still.matches) continue;
    e.target.querySelectorAll(".val").forEach((val, i) => {
      const end = val.textContent, t0 = performance.now() + i * 120;
      const step = (now) => {
        const u = Math.min(1, Math.max(0, (now - t0) / 1000)), k = 1 - (1 - u) ** 4;
        val.textContent = u === 1 ? end : end.replace(/[\d,]+(\.\d+)?/g, (n, dec) => (parseFloat(n.replace(/,/g, "")) * k).toLocaleString("en-US", { minimumFractionDigits: dec ? dec.length - 1 : 0, maximumFractionDigits: dec ? dec.length - 1 : 0 }));
        if (u < 1) requestAnimationFrame(step);
      };
      requestAnimationFrame(step);
    });
  }
}, { threshold: 0.4 });

function draw(host, groups) {
  const bars = el("div", "bars");
  const table = el("table");
  table.innerHTML = "<thead><tr><th>Measure</th><th>Engine</th><th>Value</th><th>Better</th></tr></thead>";
  const body = table.createTBody();
  for (const g of groups) {
    const block = el("div", "bargroup");
    const head = el("h4");
    head.append(el("span", "name", g.title));
    const foot = el("p", "foot");
    foot.append(el("span", "dir", `${g.unit}, ${g.better} is better`));
    if (g.badge) foot.prepend(el("span", "badge-note", g.badge));
    if (g.missed) foot.prepend(el("span", "miss", g.missed));
    block.append(head);
    const top = Math.max(...g.rows.map((r) => r.high));
    for (const r of g.rows) {
      const row = el("div", "bar" + (r.us ? " us" : ""));
      const track = el("span", "track");
      const fill = el("span", "fill");
      fill.style.width = `${(r.low / top) * 100}%`;
      track.append(fill);
      // A range: solid to the lower run, hatched up to the higher one.
      if (r.high > r.low) {
        const spread = el("span", "spread");
        spread.style.cssText = `left:${(r.low / top) * 100}%;width:${((r.high - r.low) / top) * 100}%`;
        track.append(spread);
      }
      row.append(el("span", "who", r.name), track, el("b", "val", r.text));
      block.append(row);
      const tr = body.insertRow();
      for (const t of [g.title, r.name, `${r.text} ${g.unit}`, g.better]) tr.insertCell().textContent = t;
    }
    block.append(foot);
    bars.append(block);
    seen.observe(block);
  }
  const more = el("details", "more data");
  const scroll = el("div", "table-scroll");
  scroll.tabIndex = 0;
  scroll.append(table);
  more.append(el("summary", "", "Data table"), scroll);
  host.querySelector(".chart-body").replaceChildren(bars, more);
}

export function drawCharts(metrics) {
  for (const host of document.querySelectorAll("[data-chart]")) {
    try { draw(host, CHARTS[host.dataset.chart](metrics)); }
    catch (error) { console.warn("chart", host.dataset.chart, error); }
  }
}
