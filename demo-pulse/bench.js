// Every benchmark figure on the page comes from data/benchmarks.json. This file fills the
// [data-bench] slots and draws the charts; it holds keys and layout, never values.
let metrics = new Map();

export async function loadBench() {
  const data = await (await fetch("data/benchmarks.json", { cache: "no-cache" })).json();
  metrics = new Map(Object.values(data.groups).flatMap((g) => g.metrics).map((m) => [m.id, m]));
  return data;
}
export const metric = (id) => metrics.get(id);

const num = (n) => (typeof n === "number" ? n.toLocaleString("en-US") : n);
const mb = (bytes) => (typeof bytes === "number" ? (bytes / 1e6).toFixed(0) : undefined);

// Keys that are not simply "<metric id>.<field>".
const SPECIAL = {
  "kv.bytes_per_token": () => num(metric("kv.bytesPerToken")?.value),
  "vein.kernel_count": () => metric("vein.kernelCount")?.value,
  "cell.wasm_gzip_kb": () => metric("cell.wasmGzip")?.value,
  "pulse.memory.plasma_mb": () => metric("pulse.memory")?.display.plasma.replace(" MB", ""),
  "pulse.memory.webllm_mb": () => metric("pulse.memory")?.display.rival.replace(" MB", ""),
  "cell.wasm_speedup": () => metric("cell.wasmSpeed")?.display.ratio,
  "pulse.quality.ppl.plasma": () => metric("pulse.quality.ppl.wikitext2")?.display.plasma,
  "pulse.quality.ppl.webllm": () => metric("pulse.quality.ppl.wikitext2")?.display.rival,
  "pulse.decode.overall.ratio": () => {
    const [a, b] = [metric("pulse.decode.p128"), metric("pulse.decode.p512")];
    return a && b ? `${a.ratio.min}–${b.ratio.max}×` : undefined;
  },
  "pulse.tied.full_mb": () => mb(metric("pulse.tied")?.fullFileBytes),
  "pulse.tied.tied_mb": () => mb(metric("pulse.tied")?.downloadTiedBytes),
};
const FIELDS = {
  ratio: (m) => m.display?.ratio, speedup: (m) => m.display?.speedup,
  plasma_mb: (m) => m.plasma, webllm_mb: (m) => m.rivalValue,
  saved_mb: (m) => m.savedMB, ppl_cost: (m) => m.pplCost,
  after_ms: (m) => num(m.after), before_ms: (m) => num(m.before),
  per_call_ms: (m) => m.perCallSubmissions, list_ms: (m) => m.oneList,
  cases: (m) => m.cases, heldout: (m) => m.heldout,
};

export function value(key) {
  let v = SPECIAL[key]?.();
  if (v === undefined) {
    const cut = key.lastIndexOf(".");
    const m = metric(key.slice(0, cut));
    if (m) v = FIELDS[key.slice(cut + 1)]?.(m);
  }
  if (v === undefined || v === null) {
    console.warn(`benchmarks.json has no value for "${key}"`);
    return "—";
  }
  return String(v);
}
export function fill(root = document) {
  for (const node of root.querySelectorAll("[data-bench]")) node.textContent = value(node.dataset.bench);
}

// ------------------------------------------------------------------ charts
const esc = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/"/g, "&quot;");
const span = (runs, side) => {
  const v = runs.map((r) => r[side]);
  const lo = Math.round(Math.min(...v)), hi = Math.round(Math.max(...v));
  return { v: v.reduce((a, b) => a + b, 0) / v.length, text: lo === hi ? num(lo) : `${num(lo)}–${num(hi)}` };
};
const exact = (v, unit = "") => ({ v, text: `${num(v)}${unit}` });

/* Glassware. Every vessel has a flat bottom and straight sides, and its liquid rises from zero in
   straight proportion to the value, so the drawing says exactly what the number says. */
const H = 132, RX = 15, RY = 8;
const ring = (x, y, cls) => `<ellipse cx="${x}" cy="${y}" rx="${RX}" ry="${RY}" class="${cls}"/>`;
const wall = (x, top, base) => `M${x - RX} ${top}V${base}A${RX} ${RY} 0 0 0 ${x + RX} ${base}V${top}`;

function vial(x, base, h, kind) {
  let s = "";
  if (h > 0) s += `<path d="${wall(x, base - h, base)}A${RX} ${RY} 0 0 0 ${x - RX} ${base - h}Z" class="v-liquid ${kind}"/>` + ring(x, base - h, `v-surface ${kind}`);
  const top = base - H - 10;
  return s + `<path d="${wall(x, top, base)}" class="v-glass"/>` + ring(x, top, "v-glass") +
    `<ellipse cx="${x}" cy="${top}" rx="${RX + 3}" ry="${RY + 2}" class="v-glass"/>`;
}
// A blood bag: hanger above the fill range, ports below the zero line.
function bag(x, base, h, kind) {
  const w = 40, l = x - w / 2, top = base - H - 8;
  return (h > 0 ? `<path d="M${l} ${base - h}H${l + w}V${base}H${l}Z" class="v-liquid ${kind}"/>` : "") +
    `<path d="M${l} ${top}H${l + w}V${base}H${l}Z" class="v-glass"/>` +
    `<path d="M${l + w} ${top}l6 -4V${base - 4}l-6 4" class="v-glass"/><path d="M${l} ${top}l6 -4H${l + w + 6}" class="v-glass"/>` +
    `<path d="M${x - 8} ${top - 4}v-7h16v7" class="v-glass"/><circle cx="${x}" cy="${top - 8}" r="1.8" class="v-glass"/>` +
    `<path d="M${x - 10} ${base}v8h5v-8M${x + 5} ${base}v8h5v-8" class="v-glass"/>`;
}

const wrap = (text, chars) => text.split(/(?<=[\s-])/).reduce((lines, word) => {
  if (lines.length && (lines.at(-1) + word).trimEnd().length <= chars) lines[lines.length - 1] += word;
  else lines.push(word);
  return lines;
}, []).map((l) => l.trim());

/** groups: [{ label, note, miss, joke, bars: [{ name, v, text, kind }], marker }] */
function glassSvg(id, title, desc, groups, { width, shape = "vial" }) {
  const max = Math.max(...groups.flatMap((g) => [...g.bars.map((b) => b.v), g.marker?.v || 0]));
  const narrow = width < 500;
  const vessel = shape === "bag" ? bag : vial;
  const most = Math.max(...groups.map((g) => g.bars.length));
  const slot = narrow ? Math.min(100, Math.floor(width / Math.max(2, most))) : 96;
  const groupWidth = Math.max(most * slot, narrow ? (most === 1 ? 100 : width) : most === 1 ? 110 : 190);
  const perRow = Math.max(1, Math.min(groups.length, Math.floor(width / groupWidth)));
  const cell = width / perRow, chars = Math.floor((cell - 12) / 7.6);
  const heads = groups.map((g) => {
    const lines = wrap(g.label, chars).map((t) => ({ t, cls: "c-label" }));
    if (g.note) lines.push(...wrap(g.note, chars).map((t) => ({ t, cls: "c-note" })));
    if (g.miss) lines.push({ t: (g.miss === true ? "missed" : g.miss).toUpperCase(), cls: "c-tag-text" });
    if (g.joke) lines.push(...wrap(g.joke, chars).map((t) => ({ t, cls: "c-joke" })));
    return lines;
  });
  let out = "", y = 0;
  for (let at = 0; at < groups.length; at += perRow) {
    const row = groups.slice(at, at + perRow);
    const headHeight = Math.max(...row.map((_, i) => heads[at + i].length)) * 17 + 6;
    const names = Math.max(...row.flatMap((g) => g.bars.map((b) => wrap(b.name, Math.floor(slot / 7.4)).length)));
    const base = y + headHeight + H + 30;
    row.forEach((g, i) => {
      const left = i * cell, mid = left + cell / 2;
      heads[at + i].forEach((line, n) => {
        const ly = y + 14 + n * 17;
        if (line.cls === "c-tag-text") {
          const w = line.t.length * 7.3 + 10;
          out += `<rect x="${mid - w / 2}" y="${ly - 12}" width="${w}" height="16" class="c-tag"/>`;
        }
        out += `<text x="${mid}" y="${ly}" class="${line.cls}" text-anchor="middle">${esc(line.t)}</text>`;
      });
      const start = mid - (g.bars.length * slot) / 2;
      g.bars.forEach((b, n) => {
        const x = start + n * slot + slot / 2;
        out += vessel(x, base, (H * b.v) / max, b.kind);
        const label = wrap(b.name, Math.floor(slot / 7.4));
        label.forEach((t, k) => { out += `<text x="${x}" y="${base + 26 + k * 15}" class="c-name" text-anchor="middle">${esc(t)}</text>`; });
        const [figure, ...unit] = b.text.split(" ");
        out += `<text x="${x}" y="${base + 26 + names * 15}" class="c-value" text-anchor="middle">${esc(figure)}</text>` +
          `<text x="${x}" y="${base + 41 + names * 15}" class="c-value" text-anchor="middle">${esc(unit.join(" "))}</text>`;
      });
      if (g.marker) {
        const my = base - (H * g.marker.v) / max;
        out += `<line x1="${start + 4}" x2="${start + g.bars.length * slot - 4}" y1="${my}" y2="${my}" class="c-marker"/>`;
      }
      // The zero line every vessel stands on.
      out += `<line x1="${start + 6}" x2="${start + g.bars.length * slot - 6}" y1="${base + 11}" y2="${base + 11}" class="c-zero"/>`;
    });
    y = base + 41 + names * 15 + 22;
  }
  return `<svg class="chart-svg" viewBox="0 0 ${width} ${y}" width="${width}" height="${y}" role="img" aria-labelledby="${id}-t ${id}-d">` +
    `<title id="${id}-t">${esc(title)}</title><desc id="${id}-d">${esc(desc)}</desc>` +
    `<defs><pattern id="${id}-h" width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="5" height="5" class="h-bg"/><line x1="0" y1="0" x2="0" y2="5" class="h-line"/></pattern></defs>` +
    `${out.replace(/class="(v-liquid|v-surface) them"/g, `class="$1 them" style="fill:url(#${id}-h)"`)}</svg>`;
}

function table(groups) {
  const rows = groups.map((g) => `<tr><th>${esc(g.label)}</th><td>${g.bars.map((b) => `${esc(b.name)}: ${esc(b.text)}`).join("<br>")}` +
    (g.marker ? `<br>${esc(g.marker.name)}: ${esc(g.marker.v)}` : "") + `</td><td>${esc([g.miss === true ? "missed" : g.miss, g.note].filter(Boolean).join(", "))}</td></tr>`).join("");
  return `<details class="more data"><summary>Data table</summary><div class="table-scroll" tabindex="0"><table><thead><tr><th>Measure</th><th>Values</th><th>Note</th></tr></thead><tbody>${rows}</tbody></table></div></details>`;
}

const pair = (p, r, rivalName = "WebLLM", us = "Pulse") => [{ name: us, ...p, kind: "us" }, { name: rivalName, ...r, kind: "them" }];
const speeds = (id, label, unit) => {
  const m = metric(id);
  return { label, note: `Pulse ${m.display.ratio}${m.lowerIsBetter ? " the time" : " the speed"}`, miss: m.result === "missed",
    bars: pair(span(m.runs, "plasma"), span(m.runs, "rival")).map((b) => ({ ...b, text: `${b.text} ${unit}` })) };
};
const CORPORA = [["wikitext2", "English (WikiText-2)"], ["python", "Python (MBPP)"], ["spanish", "Spanish (FLORES)"], ["chinese", "Chinese (FLORES)"]];

const CHARTS = {
  b1: ["B1 · Writing speed", "Heart rate: tokens per second while writing. Higher is better.", () => [
    speeds("pulse.decode.p128", "128-token prompt", "tok/s"), speeds("pulse.decode.p512", "512-token prompt", "tok/s")]],
  b2: ["B2 · Prompt reading", "Tokens per second while reading a prompt. Higher is better. The target was missed: this one needs a transfusion.", () => [
    speeds("pulse.prefill.p128", "128 tokens", "tok/s"), speeds("pulse.prefill.p512", "512 tokens", "tok/s")]],
  b3: ["B3 · First token", "Time to the first token. Lower is better. The target was missed: a slow first beat.", () => [
    speeds("pulse.ttft.p128", "128-token prompt", "ms")]],
  b4: ["B4 · Peak memory", "Peak memory: how much each one draws from you. Lower is better.", () => {
    const m = metric("pulse.memory");
    return [{ label: "Peak memory", note: `Pulse ${m.display.ratio}`, bars: pair(exact(m.plasma, " MB"), exact(m.rivalValue, " MB")) }];
  }, { shape: "bag" }],
  b5: ["B5 · Engine size", "Engine code, gzipped. Lower is better.", () => {
    const m = metric("pulse.engine");
    return [{ label: "Engine, gzip", bars: pair(exact(m.plasma, " MB"), exact(m.rivalValue, " MB")) }];
  }, { shape: "bag" }],
  b6: ["B6 · Download size", "Model weights downloaded. Lower is better. Missed by a few drops.", () => {
    const m = metric("pulse.download");
    return [{ label: "Model download", miss: m.result, bars: pair(exact(m.plasma, " MB"), exact(m.rivalValue, " MB")) }];
  }, { shape: "bag" }],
  b7: ["B7 · Perplexity", "How badly each engine predicts real text. Lower is better. The line marks the full-precision reference.", () =>
    CORPORA.map(([id, label]) => {
      const m = metric("pulse.quality.ppl." + id);
      return { label, bars: pair(exact(m.plasma), exact(m.rivalValue)), marker: { name: "FP16 reference", v: m.fp16Reference } };
    })],
  b8: ["B8 · Next-word match", "Blood match: how often each engine picks the same next word as the full-precision model. Higher is better.", () =>
    CORPORA.map(([id, label]) => {
      const m = metric("pulse.quality.top1." + id);
      return { label, bars: pair(exact(m.plasma, "%"), exact(m.rivalValue, "%")) };
    })],
  b9: ["B9 · First word, with reuse", "Milliseconds to the first word, before and after KV-cache reuse. Lower is better. Linear scale: the after vials really are that empty.", () =>
    ["repeat2000", "repeat3900", "chat", "disk2000"].map((id) => {
      const m = metric("kv." + id);
      return { label: m.label, note: `${m.display.speedup} faster`, bars: [
        { name: "Before", ...exact(m.before, " ms"), kind: "them" }, { name: "After", ...exact(m.after, " ms"), kind: "us" }] };
    })],
  b10: ["B10 · Cell in WebAssembly", "Megabytes of text tokenized per second in Node 22, per vocabulary. Higher is better.", () =>
    Object.entries(metric("cell.wasmSpeed").perVocab).map(([vocab, v]) => ({ label: vocab, note: `${v.ratio}× the best rival`,
      bars: [{ name: "Cell", ...exact(v.plasmaMBs, " MB/s"), kind: "us" },
        ...Object.entries(v.rivalsMBs).map(([name, n]) => ({ name, ...exact(n, " MB/s"), kind: "them" }))] }))],
  b11: ["B11 · Cell peak memory", "Peak memory on one thread. Cell's figure and its share of the lowest-memory rival. Lower is better.", () =>
    Object.entries(metric("cell.memory").perVocab).map(([vocab, v]) => ({ label: vocab, note: `${v.ratio}× the lowest rival`,
      bars: [{ name: "Cell", ...exact(v.plasmaMB, " MB"), kind: "us" }] })), { shape: "bag" }],
};

export function drawCharts(narrow) {
  for (const host of document.querySelectorAll("[data-chart]")) {
    const [title, desc, groups, options = {}] = CHARTS[host.dataset.chart];
    const open = host.querySelector("details")?.open;
    try {
      const data = groups();
      host.innerHTML = `<div class="win-bar"><span class="win-title">${esc(title)}</span></div><div class="chart-body">` +
        `<p class="note">${esc(desc)}</p>${glassSvg(host.dataset.chart, title, desc, data, { ...options, width: narrow ? 300 : 640 })}${table(data)}</div>`;
      if (open) host.querySelector("details").open = true;
    } catch (error) {
      console.warn(`Chart ${host.dataset.chart} has missing data`, error);
      host.textContent = "—";
    }
  }
}
