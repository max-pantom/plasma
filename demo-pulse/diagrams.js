// The architecture diagrams, in the same isometric line language as the stack drawing: plates,
// blocks, and blood moving between them in tubes. Text is real text. Measurements come from
// data/benchmarks.json. Motion is SVG animation that runs only while the drawing is on screen.
import { iso, points, box } from "./figures.js";
import { metric, value } from "./bench.js";

const esc = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/"/g, "&quot;");
const svg = (id, title, desc, w, h, body) =>
  `<svg class="dia iso" viewBox="0 0 ${w} ${h}" width="${w}" height="${h}" role="img" aria-labelledby="${id}-t ${id}-d">` +
  `<title id="${id}-t">${esc(title)}</title><desc id="${id}-d">${esc(desc)}</desc>${body}</svg>`;
const text = (x, y, s, cls = "", anchor = "start") => `<text x="${x}" y="${y}" class="${cls}" text-anchor="${anchor}">${esc(s)}</text>`;

/* ---------------------------------------------------------------- blood vessels */
const tube = (d, cls = "") => `<g class="tube ${cls}"><path d="${d}" class="t-wall"/><path d="${d}" class="t-blood"/></g>`;
const drop = (d, dur, delay = 0) =>
  `<circle r="2.6" class="drop"><animateMotion dur="${dur}s" begin="-${delay + 0.05}s" repeatCount="indefinite" path="${d}"/></circle>`;
const flow = (d, dur = 1.6, n = 1, cls = "") => tube(d, cls) + Array.from({ length: n }, (_, i) => drop(d, dur, (dur * i) / n)).join("");

/* ---------------------------------------------------------------- things that sit on plates */
const flat = (cx, cy, rx, cls = "g-fill") => `<ellipse cx="${cx}" cy="${cy}" rx="${rx}" ry="${rx * 0.58}" class="${cls}"/>`;
const cube = (cx, cy, w, h, cls = "acc") => box(iso(cx, cy - w / 2), 0, 0, 0, w, w, h, cls);
const HEART = "M0 10C-15 0 -13 -12 -6 -12C-2 -12 0 -9 0 -6C0 -9 2 -12 6 -12C13 -12 15 0 0 10Z";
// One beat every 0.9 seconds, well under three flashes a second.
const heart = (x, y, size = 1) => `<g transform="translate(${x} ${y}) scale(${size})"><g><path d="${HEART}" class="g-heart" transform="translate(3 -2)"/><path d="${HEART}" class="g-heart"/>` +
  `<animateTransform attributeName="transform" type="scale" values="1;1.18;0.98;1.08;1;1" keyTimes="0;0.12;0.24;0.36;0.5;1" dur="0.9s" repeatCount="indefinite"/></g></g>`;

const GLYPHS = {
  words: (x, y) => [-9, 0, 9].map((d, i) => cube(x + d, y - 3 + d / 2, 6, 5 + i)).join(""),
  cells: (x, y) => [[-11, -2], [2, -9], [8, 3], [-3, 4]].map(([a, b]) => flat(x + a, y + b - 3, 7, "g-cell") + flat(x + a, y + b - 3, 2.6, "g-dimple")).join(""),
  heart: (x, y) => heart(x, y - 10),
  vein: (x, y) => `<path d="M${x - 18} ${y}C${x - 6} ${y - 22} ${x + 6} ${y + 8} ${x + 18} ${y - 14}" class="g-vein"/>`,
  tape: (x, y) => [0, 1, 2, 3].map((i) => cube(x - 15 + i * 10, y - 9 + i * 5.8, 8, 4)).join(""),
  capillaries: (x, y) => `<path d="M${x} ${y - 20}V${y - 10}M${x} ${y - 10}L${x - 14} ${y + 2}M${x} ${y - 10}V${y + 6}M${x} ${y - 10}L${x + 14} ${y + 2}" class="g-vein"/>`,
  pass: (x, y) => cube(x, y - 2, 18, 8),
  grid: (x, y) => [-1, 0, 1].flatMap((a) => [-1, 0, 1].map((b) => cube(x + (a - b) * 7, y + (a + b) * 4, 6, 3 + ((a + b + 2) % 3) * 2))).join(""),
  layers: (x, y) => [0, 1, 2, 3, 4].map((i) => box(iso(x, y - 10 - i * 6), 0, 0, 0, 20, 20, 3, "acc")).join(""),
  bars: (x, y) => [8, 15, 5, 11].map((h, i) => cube(x - 15 + i * 10, y - 9 + i * 5.8, 7, h)).join(""),
  drop: (x, y) => `<path d="M${x} ${y - 24}C${x + 5} ${y - 15} ${x + 10} ${y - 10} ${x + 10} ${y - 5}A10 9 0 0 1 ${x - 10} ${y - 5}C${x - 10} ${y - 10} ${x - 5} ${y - 15} ${x} ${y - 24}Z" class="g-heart"/>`,
  pick: (x, y) => cube(x - 9, y - 3, 8, 3, "") + cube(x + 9, y - 3, 8, 3, "") + cube(x, y - 4, 10, 15),
  gate: (x, y) => cube(x - 10, y - 4, 6, 18, "") + cube(x + 10, y + 6, 6, 18, "") + `<path d="M${x - 10} ${y - 20}L${x + 10} ${y - 10}" class="g-vein"/>`,
  block: (x, y) => cube(x, y - 1, 22, 16),
  window: (x, y) => `<path d="M${x - 14} ${y - 24}L${x + 14} ${y - 10}V${y + 4}L${x - 14} ${y - 10}ZM${x - 14} ${y - 19}L${x + 14} ${y - 5}" class="g-fill"/>`,
  stem: (x, y) => `<path d="M${x - 8} ${y - 8}L${x - 19} ${y - 20}M${x + 8} ${y - 8}L${x + 19} ${y - 20}M${x} ${y - 14}V${y - 28}" class="g-vein"/>` +
    flat(x, y - 6, 12, "g-cell") + flat(x, y - 6, 4.5, "g-heart") + [[-19, -20], [19, -20], [0, -28]].map(([a, b]) => flat(x + a, y + b, 4, "g-cell")).join(""),
  iv: (x, y) => `<path d="M${x - 9} ${y - 34}h18v17l-5 6h-8l-5 -6Z" class="g-fill"/><path d="M${x - 8} ${y - 27}h16v10l-5 5h-6l-5 -5Z" class="g-heart"/>` +
    `<path d="M${x - 3} ${y - 34}v-5h6v5M${x} ${y - 11}V${y - 2}" class="g-vein thin"/>` + drop(`M${x} ${y - 10}V${y}`, 1.4),
  metal: (x, y) => cube(x, y - 1, 20, 18, ""),
};

// A plate with something on it. kind: "" solid, "us" blood-topped, "planned" outline only.
const S = 40, T = 9;
function plate(cx, cy, glyph, kind = "", step) {
  const p = iso(cx, cy - S / 2 + T);
  return `<g class="station ${kind}"${step === undefined ? "" : ` data-step="${step}"`}>` +
    box(p, 0, 0, 0, S, S, T, kind === "planned" ? "ghostbox" : kind === "us" ? "acc" : "") + (GLYPHS[glyph]?.(cx, cy) ?? "") + "</g>";
}
const words = (x, cy, lines, anchor = "start") =>
  lines.map((l, i) => text(x, cy - (lines.length > 2 ? 14 : 6) + i * 16, l, i ? "d-sub" : "d-title", anchor)).join("");

/** Plates one under another, joined by a tube, with the words beside them. */
function column(nodes, { cx = 40, y = 44, pitch = 82, labelX = cx + 46 } = {}) {
  let tubes = "", plates = "";
  nodes.forEach((n, i) => {
    const cy = y + i * pitch;
    if (i) tubes += flow(`M${cx} ${cy - pitch + 18}V${cy - 6}`, 1.2 + (i % 3) * 0.15, 1, n.k === "planned" ? "planned" : "");
    plates += plate(cx, cy, n.g, n.k, n.step) + words(labelX, cy, n.t);
  });
  return { out: tubes + plates, end: y + (nodes.length - 1) * pitch + 34 };
}
const columns = (title, desc, nodes, wide = 440) => (id, narrow) => {
  const cx = narrow ? 40 : 70;
  const c = column(nodes(narrow), { cx });
  return svg(id, title, desc, narrow ? 300 : wide, c.end, c.out);
};

/* ---------------------------------------------------------------- D2 circulation */
const STEPS = [
  ["words", ["messages"]], ["heart", ["chat template", "Pulse"], "us"], ["cells", ["Cell chops", "text → ids"], "us"],
  ["vein", ["KV reuse check", "skip the known part"], "us"], ["drop", ["prefill", "new tokens only"], "us"], ["layers", ["24 layers", "on the GPU"], "us"],
  ["bars", ["logits", "151,936 scores"]], ["pick", ["pick / sample"], "us"], ["gate", ["stop?"]], ["cells", ["Cell joins", "id → text"], "us"], ["window", ["onToken", "a word appears"]],
];
function d2(id, narrow) {
  const title = "One lap of the circulation: a generation step";
  const desc = "Messages pass through the chat template and Cell, a reuse check, prefill, 24 layers on the GPU, logits and sampling. Unless it is time to stop, the next token goes round again to the 24 layers. Pulse beats once per token.";
  const node = (i) => ({ g: STEPS[i][0], t: [`${i + 1}. ${STEPS[i][1][0]}`, ...STEPS[i][1].slice(1)], k: STEPS[i][2], step: i });
  if (narrow) {
    const c = column(STEPS.map((_, i) => node(i)), { cx: 82 });
    const from = 44 + 8 * 82, to = 44 + 5 * 82;
    const loop = flow(`M46 ${from}H18V${to}H46`, 3, 3);
    return svg(id, title, desc, 300, c.end + 34, loop + c.out + heart(18, (from + to) / 2, 0.9) +
      text(4, c.end + 14, "Not done? Round again: next token,", "d-note") + text(4, c.end + 30, "one beat of the pump each.", "d-note"));
  }
  const L = 60, R = 480, y = (row) => 50 + row * 86;
  let tubes = "", plates = "";
  const at = STEPS.map((_, i) => (i < 6 ? [L, y(i)] : [R, y(11 - i)]));
  at.forEach(([x, cy], i) => {
    if (i && i !== 6) {
      const [px, py] = at[i - 1];
      tubes += flow(py < cy ? `M${px} ${py + 18}V${cy - 6}` : `M${px} ${py - 8}V${cy + 18}`);
    }
    const n = node(i);
    plates += plate(x, cy, n.g, n.k, i) + words(x + 46, cy, n.t);
  });
  tubes += flow(`M${L} ${y(5) + 20}V${y(5) + 52}H${R}V${y(5) + 20}`, 3, 2);
  // The way back: from "stop?" through the heart to the 24 layers.
  tubes += flow(`M${R - 34} ${y(3)}H320V${y(5)}H200`, 2.7, 3);
  const beat = heart(320, y(4), 1.7) + text(290, y(4) - 6, "not done?", "d-title", "end") + text(290, y(4) + 10, "next token", "d-sub", "end") +
    text(338, y(4) + 36, "one beat per token", "d-note");
  return svg(id, title, desc, 660, y(5) + 70, tubes + plates + beat);
}

/* ---------------------------------------------------------------- slabs for sizes */
// A block seen from the front and a little above: its width is exactly the size it stands for.
function slab(x, y, w, h, cls) {
  const d = 9;
  return `<g class="box ${cls}"><polygon class="e ft" points="${points([[x, y], [x + d, y - d], [x + w + d, y - d], [x + w, y]])}"/>` +
    `<polygon class="e fr" points="${points([[x + w, y], [x + w + d, y - d], [x + w + d, y + h - d], [x + w, y + h]])}"/>` +
    `<polygon class="e fl" points="${points([[x, y], [x + w, y], [x + w, y + h], [x, y + h]])}"/></g>`;
}

/* ---------------------------------------------------------------- D3 memory */
function d3(id, narrow) {
  const tied = metric("pulse.tied"), gpu = metric("pulse.weights.gpu"), perToken = value("kv.bytes_per_token");
  const W = narrow ? 300 : 640, full = tied.fullFileBytes, mbs = (b) => (b / 1e6).toFixed(1) + " MB";
  const L = W - 14, cut = L * (tied.downloadTiedBytes / full), head = L * (tied.headerBytes / full);
  let out = text(2, 14, `The model file: ${full.toLocaleString("en-US")} bytes`, "d-title") +
    slab(2 + cut, 34, L - cut, 40, "ghostbox") + slab(2 + head, 34, cut - head, 40, "acc") + slab(2, 34, head, 40, "") +
    text(2, 94, `Downloaded: ${mbs(tied.downloadTiedBytes)}`, "d-title") +
    text(2, 111, `header ${mbs(tied.headerBytes)} + 4-bit weights`, "d-sub") +
    text(W - 2, narrow ? 130 : 94, `Skipped: ${tied.display.saved_mb}`, "d-title", "end") +
    text(W - 2, narrow ? 147 : 111, "8-bit output layer", "d-sub", "end");
  let y = narrow ? 180 : 146;
  out += text(2, y, "On the GPU, at a 4,096-token context", "d-title") +
    text(2, y + 18, `Weights ${mbs(gpu.plasma)} · all buffers ${mbs(gpu.allGpuBuffersContext4096)}`, "d-sub") +
    text(2, y + 46, "KV-cache: one K and V row per layer", "d-title");
  y += 66;
  const lw = narrow ? 66 : 90, step = (W - lw - 12) / 11;
  for (const name of ["layer 1", "layer 2", "layer 3", "…", "layer 24"]) {
    out += text(2, y + 12, name, "d-sub");
    if (name !== "…") for (let i = 0; i < 11; i++) out += slab(lw + i * step, y, step - 9, 16, i < 7 ? "acc" : "ghostbox");
    y += 30;
  }
  out += text(2, y + 14, "filled: tokens so far · outline: free", "d-note") +
    text(2, y + 36, `${perToken} bytes per token (f32)`, "d-title") +
    text(2, y + 53, narrow ? "24 layers × 2 × 2 heads × 64 × 4" : "24 layers × 2 (K, V) × 2 KV heads × 64 × 4 bytes", "d-note");
  return svg(id, "Memory: what is downloaded and what is kept", `The download is ${mbs(tied.downloadTiedBytes)} of a ${mbs(full)} file; the 8-bit output layer is skipped. The KV-cache grows by ${perToken} bytes per token.`, W, y + 64, out);
}

/* ---------------------------------------------------------------- D4 what is already in the veins */
function d4(id, narrow) {
  const W = narrow ? 300 : 560, x0 = narrow ? 14 : 90, step = narrow ? 23 : 30, w = step * 0.55;
  const cell = (i, y, cls) => cube(x0 + i * step, y, w, 9, cls);
  let out = text(2, 14, "Last chat, still in the veins", "d-title") + tube(`M2 46H${x0 + 8 * step - 10}`);
  for (let i = 0; i < 8; i++) out += cell(i, 46, "acc");
  out += text(2, 84, "New prompt", "d-title") + tube(`M2 116H${x0 + 12 * step - 14}`);
  for (let i = 0; i < 8; i++) out += cell(i, 116, "acc");
  for (let i = 8; i < 12; i++) out += cell(i, 116, "ghostbox");
  out += flow(`M${W - 4} 150H${x0 + 8 * step}V126`, 1.8, 3) +
    text(x0 - 8, 142, "reused: not pumped again", "d-sub") + text(W - 2, 170, "only these move", "d-sub", "end");
  const c = column([
    { g: "words", t: ["new prompt ids"] },
    { g: "gate", t: ["reuseKv on? (default yes)", "no → compute every token"] },
    { g: "vein", t: narrow ? ["common start with the", "last chat in memory,", "at most length − 1"] : ["common start with the last chat", "in memory, at most length − 1"], k: "us" },
    { g: "tape", t: narrow ? ["saveKv on and more to", "match? Check saved", "chats: same model and", "engine, checksum ok"] : ["saveKv on, and could match more?", "check saved chats: same model and engine,", "checksum passes, keep the longest"] },
    { g: "heart", t: narrow ? ["reuse N tokens, pump", "the rest (always the", "last prompt token)"] : ["reuse N tokens, pump the rest", "the last prompt token is always recomputed"], k: "us" },
    { g: "drop", t: ["same answer as from scratch", `${value("kv.equivalence.cases")} cases · ${value("kv.equivalence.heldout")} held out`] },
  ], { cx: 40, y: 224, pitch: narrow ? 92 : 82 });
  return svg(id, "Blood already in the veins is not pumped again", "The new prompt shares its start with the last chat, so those tokens are reused. Only the new tokens are computed, always including the last one, and the answer is the same as from scratch.", W, c.end, out + c.out);
}

/* ---------------------------------------------------------------- D5, D8, D9 */
const d5 = columns("From one step to GPU work", "Pulse in WebAssembly writes a command list in memory. Capillary replays it into a WebGPU compute pass, the Vein kernels run, and the result is read back.", (n) => [
  { g: "heart", t: ["Pulse, in WebAssembly", "pulse_record / pulse_patch"], k: "us" },
  { g: "tape", t: n ? ["command list in memory", "id x y z, buffers, params"] : ["command list in WASM memory", "id x y z storageCount paramCount …"] },
  { g: "capillaries", t: ["Capillary: replay(), read()", "bind groups reused"], k: "us" },
  { g: "pass", t: ["one WebGPU compute pass"] },
  { g: "grid", t: ["Vein kernels on the GPU"], k: "us" },
  { g: "drop", t: ["readback → WASM", "then Blood picks a token"] },
]);
const d8 = columns("From Blood to the browser", "Blood sources are built to one WebAssembly module, which the page loads with two JavaScript files, Capillary and the WGSL kernels.", (n) => [
  { g: "drop", t: n ? [".blood sources", "plasma-tok · pulse", "pulse-text · vein · wasm"] : [".blood sources", "plasma-tok · pulse · pulse-text · vein · pulse-wasm"] },
  { g: "heart", t: n ? ["blood build pulse_wasm", "--emit cdylib --opt 3", "--lto full"] : ["blood build pulse_wasm", "--target wasm32-unknown-unknown --emit cdylib", "--opt 3 --lto full"], k: "us" },
  { g: "gate", t: ["wasm-ld"] },
  { g: "block", t: ["pulse.wasm", "Cell, template, sampler"], k: "us" },
  { g: "tape", t: ["+ pulse.js, kv.js,", "capillary.js and", `${value("vein.kernel_count")} WGSL kernels`] },
  { g: "window", t: ["your browser, on WebGPU"] },
], 500);
const d9 = columns("One transformer layer", "RMSNorm, query, key and value projections, RoPE with KV writes, attention, output projection, residual add, then RMSNorm, gate and up projections, SwiGLU, down projection and another residual add.", () => [
  { g: "words", t: ["x goes in"] }, { g: "bars", t: ["RMSNorm", "rmsnorm"], k: "us" }, { g: "grid", t: ["Q, K, V projections", "matmul_q4"], k: "us" },
  { g: "tape", t: ["RoPE, keep K and V", "rope_cache"], k: "us" }, { g: "capillaries", t: ["attention", "attention"], k: "us" },
  { g: "block", t: ["project, add x back", "matmul_q4 · residual_add"], k: "us" }, { g: "bars", t: ["RMSNorm", "rmsnorm"], k: "us" },
  { g: "gate", t: ["gate, up, SwiGLU", "one kernel in prefill"], k: "us" },
  { g: "block", t: ["project down, add back", "matmul_q4 · residual_add"], k: "us" }, { g: "drop", t: ["x′ flows on", "× 24 layers"] },
], 380);

/* ---------------------------------------------------------------- D6 two bodies */
function d6(id, narrow) {
  const engine = metric("pulse.engine");
  const ours = [["Blood → WASM", "+ JS and WGSL"], [`${engine.display.plasma} engine`], ["4-bit GGUF", "tied output"], ["f32 in prefill"], ["KV reuse"]];
  const theirs = [["WebLLM runtime"], [`${engine.display.rival} engine`], ["4-bit MLC", "q4f16_1"], ["f16 in prefill"], ["not compared"]];
  const tower = (x, y, name, rows, kind) => text(x, y + 14, name, "d-title") + rows.map((t, i) => {
    const cy = y + 52 + i * 46;
    return plate(x + 36, cy, "", kind) + words(x + 82, cy + 6, t);
  }).reverse().join("");
  const body = narrow ? tower(2, 0, "Plasma Pulse", ours, "us") + tower(2, 290, "WebLLM 0.2.89", theirs, "")
    : tower(30, 0, "Plasma Pulse", ours, "us") + tower(330, 0, "WebLLM 0.2.89", theirs, "");
  return svg(id, "Plasma and WebLLM side by side", "Pulse is Blood compiled to WebAssembly with a tied 4-bit output; WebLLM ships a much larger runtime and computes prefill in 16-bit.", narrow ? 300 : 560, narrow ? 570 : 280, body);
}

/* ---------------------------------------------------------------- D7 roadmap */
const ROAD = [
  ["cells", ["Cell", "done"], "us"], ["heart", ["Pulse+Vein", "done"], "us"], ["vein", ["KV reuse", "done"], "us"], ["window", ["Launch site", "in progress"], ""],
  ["stem", ["Stem", "cell, next"], "planned"], ["iv", ["Infusion", "IV drip"], "planned"], ["metal", ["Metal Vein", "planned"], "planned"],
];
function d7(id, narrow) {
  const title = "Roadmap: the bloodstream", desc = "Cell, Pulse with Vein and KV reuse are done. The launch site is in progress. Stem is next, then Infusion and a native Metal backend for Vein.";
  if (narrow) {
    const c = column(ROAD.map(([g, t, k]) => ({ g, t, k })), { cx: 46, y: 50, pitch: 88 });
    return svg(id, title, desc, 300, c.end, c.out);
  }
  let tubes = "", plates = "";
  ROAD.forEach(([g, t, k], i) => {
    const x = 46 + i * 102;
    if (i) tubes += flow(`M${x - 70} 62H${x - 34}`, 1.4, 1, k === "planned" ? "planned" : "");
    plates += plate(x, 56, g, k) + words(x, 104, t, "middle");
  });
  return svg(id, title, desc, 704, 124, tubes + plates);
}

/* ---------------------------------------------------------------- D10 the transfusion */
function d10(id, narrow) {
  const tied = metric("pulse.tied"), W = narrow ? 300 : 560, L = W - 14;
  const cut = L * (tied.downloadTiedBytes / tied.fullFileBytes), head = L * (tied.headerBytes / tied.fullFileBytes);
  const gx = W * 0.32;
  const out = text(2, 14, `GGUF on Hugging Face, ${value("pulse.tied.full_mb")} MB`, "d-title") +
    flow(`M${2 + head / 2} 74V104H${gx - 14}V140`, 2.2, 2) + flow(`M${2 + cut * 0.62} 74V118H${gx + 6}V140`, 1.8, 3) +
    slab(2 + cut, 34, L - cut, 40, "ghostbox") + slab(2 + head, 34, cut - head, 40, "acc") + slab(2, 34, head, 40, "") +
    text(2 + cut + (L - cut) / 2, 94, "not asked for", "d-sub", "middle") +
    plate(gx, 160, "grid", "us") + words(gx + 46, 160, ["your GPU"]) +
    text(2, 204, narrow ? "1. header: Blood reads the layout" : "Range 1: the header, so Blood reads the layout", "d-sub") +
    text(2, 221, narrow ? "2. weights: straight to the GPU" : "Range 2: the weights, straight to the GPU", "d-sub");
  return svg(id, "A transfusion, not the whole donor: the tied download", `Pulse requests the header and then the weights, leaving out most of the ${tied.display.saved_mb} 8-bit output layer.`, W, 230, out);
}

const DIAGRAMS = { d2, d3, d4, d5, d6, d7, d8, d9, d10 };

/* ---------------------------------------------------------------- motion only where it is seen */
const reduced = matchMedia("(prefers-reduced-motion: reduce)");
const visible = new WeakSet();
const still = () => reduced.matches || document.documentElement.dataset.motion === "off";
function settle(svgNode) {
  if (visible.has(svgNode) && !still()) svgNode.unpauseAnimations();
  else svgNode.pauseAnimations();
}
const watcher = new IntersectionObserver((entries) => {
  for (const { target, isIntersecting } of entries) {
    if (isIntersecting) visible.add(target); else visible.delete(target);
    settle(target);
  }
});
const settleAll = () => document.querySelectorAll("svg.dia").forEach(settle);
reduced.addEventListener("change", settleAll);
new MutationObserver(settleAll).observe(document.documentElement, { attributeFilter: ["data-motion"] });

export function drawDiagrams(narrow) {
  for (const host of document.querySelectorAll("[data-dia]")) {
    try {
      host.innerHTML = DIAGRAMS[host.dataset.dia](host.dataset.dia, narrow);
      host.firstElementChild.pauseAnimations();
      watcher.observe(host.firstElementChild);
    } catch (error) { console.warn(`Diagram ${host.dataset.dia} has missing data`, error); host.textContent = "—"; }
  }
}

/** Walks a highlight through the numbered stages of D2, once. */
export function playStep(host) {
  clearTimeout(host.timer);
  let i = 0;
  const next = () => {
    host.querySelectorAll("[data-step]").forEach((n) => n.classList.toggle("lit", Number(n.dataset.step) === i));
    if (i++ <= STEPS.length) host.timer = setTimeout(next, 520);
  };
  next();
}
