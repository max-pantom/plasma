// The explanatory figures. Each is drawn in code, 360 units wide so it reads at phone width,
// with 30 degree isometric solids, arrows that show direction, and parts that move apart on hover.
import { iso, box, poly, points } from "./figures.js";

const f = (n) => Math.round(n * 10) / 10;
const num = (n) => n.toLocaleString("en-US");

const text = (x, y, s, cls = "", anchor = "start") => `<text x="${f(x)}" y="${f(y)}" class="${cls}" text-anchor="${anchor}">${s}</text>`;
/** Title on the first line, small lines below. */
const note = (x, y, title, ...lines) => text(x, y, title, "t") + lines.map((l, i) => text(x, y + 14 + i * 13, l, "s")).join("");

/** A movable group: at rest it sits where it was drawn; on hover or tap it moves by (dx, dy). */
const part = (i, dx, dy, inner) => `<g class="part" style="--dx:${f(dx)}px;--dy:${f(dy)}px;--i:${i}">${inner}</g>`;

/** A square iso slab whose top face is centred on (cx, cy). */
function plate(cx, cy, w, h, cls = "") {
  return box(iso(cx, cy - w / 2 + h), 0, 0, 0, w, w, h, cls);
}
/** A small iso cube standing on the point (cx, cy). */
const cube = (cx, cy, w, h = w, cls = "acc") => box(iso(cx, cy - w / 2), 0, 0, 0, w, w, h, cls);

/** A flat box with a little depth, for things that carry text. */
function brick(x, y, w, h, cls = "", d = 5) {
  return `<g class="box ${cls}">` +
    poly([[x, y], [x + d, y - d], [x + w + d, y - d], [x + w, y]], "e ft") +
    poly([[x + w, y], [x + w + d, y - d], [x + w + d, y + h - d], [x + w, y + h]], "e fr") +
    poly([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], "e front") + "</g>";
}

/** A wire from point to point with an arrowhead, moving dashes, and optionally a travelling dot. */
function wire(pts, { flow = true, dot = 0, delay = 0, dashed = false } = {}) {
  const d = "M" + pts.map(([x, y]) => `${f(x)} ${f(y)}`).join("L");
  const [a, b] = [pts.at(-2), pts.at(-1)];
  const ang = Math.atan2(b[1] - a[1], b[0] - a[0]);
  const head = [b, [b[0] - 8 * Math.cos(ang - 0.45), b[1] - 8 * Math.sin(ang - 0.45)], [b[0] - 8 * Math.cos(ang + 0.45), b[1] - 8 * Math.sin(ang + 0.45)]];
  let s = `<path class="wire${dashed ? " dashed" : ""}" d="${d}"/>`;
  if (flow) s += `<path class="flow" d="${d}"/>`;
  s += `<polygon class="head" points="${points(head)}"/>`;
  if (dot) s += `<circle class="dot" r="3.5"><animateMotion path="${d}" dur="${dot}s" begin="-${delay}s" repeatCount="indefinite"/></circle>`;
  return s;
}

const svg = (h, title, desc, body, id, role = "img") =>
  `<svg class="fig-svg" viewBox="0 0 360 ${h}" role="${role}" aria-labelledby="${id}-t ${id}-d" focusable="false">` +
  `<title id="${id}-t">${title}</title><desc id="${id}-d">${desc}</desc>${body}</svg>`;

/* ---------------------------------------------------------------- the four parts */
function stack() {
  const rows = [
    { href: "cell.html", name: "Cell", lines: ["turns text into token", "numbers, and back"], y: 76 },
    { href: "pulse.html", name: "Pulse", lines: ["reads the model file and", "lists the GPU work"], y: 178 },
    { href: "capillary.html", name: "Capillary", lines: ["hands that list to", "WebGPU"], y: 280 },
    { href: "vein.html", name: "Vein", lines: ["GPU programs that do", "the arithmetic"], y: 382 },
  ];
  const cx = 82;
  const tops = [
    (y) => cube(cx - 22, y, 11) + cube(cx, y + 6, 11) + cube(cx + 22, y, 11),
    (y) => [0, 1, 2, 3].map((i) => plate(cx, y - 4 - i * 7, 30, 4, "acc")).join(""),
    (y) => [-14, 0, 14].map((d) => box(iso(cx + d * 0.87, y - 20 + d * 0.5), 0, 0, 0, 8, 34, 5, "acc")).join(""),
    (y) => [0, 1, 2].flatMap((i) => [0, 1, 2].map((j) => cube(cx + (i - j) * 14, y - 10 + (i + j) * 8, 10, 7))).join(""),
  ];
  let body = text(cx, 18, "your text", "t", "middle") + wire([[cx, 26], [cx, 46]], { dot: 1.2 });
  rows.forEach((r, i) => {
    if (i) body += wire([[cx, rows[i - 1].y + 42], [cx, r.y - 30]], { dot: 1.2, delay: i * 0.3 });
    body += part(i, 0, (i - 1.5) * 10, `<a href="${r.href}" class="go">` + plate(cx, r.y, 58, 12) + tops[i](r.y) +
      note(160, r.y - 10, r.name, ...r.lines) + text(160, r.y + 33, "Open " + r.name + " →", "go-text") + "</a>");
  });
  body += wire([[cx, 424], [cx, 446]], { dot: 1.2, delay: 1.2 });
  body += plate(cx, 478, 54, 8, "dim") + [0, 1, 2, 3].flatMap((i) => [0, 1, 2, 3].map((j) => cube(cx + (i - j) * 9.5, 462 + (i + j) * 5.5, 7, 4))).join("") +
    note(160, 468, "Your GPU", "the graphics chip in", "this computer");
  return svg(520, "The four parts of Plasma", "Text goes from Cell to Pulse to Capillary to Vein, which runs on the GPU. Each part links to its own page.", body, "stack", "group");
}

/* ---------------------------------------------------------------- one token, step by step */
function loop() {
  const steps = [
    ["Your message", "“Hello world”"],
    ["Cell splits it into tokens", "Hello, world → 9707, 1879"],
    ["Pulse lists the GPU work", "which program, on which data"],
    ["Vein runs the 24 layers", "on your GPU"],
    ["The next token is picked", "from 151,936 scores"],
    ["Cell turns it into text", "and it appears on screen"],
  ];
  const y = (i) => 44 + i * 86, x = 64;
  const glyph = [
    (cy) => brick(x - 17, cy - 12, 30, 20, "acc") + text(x - 2, cy + 2, "Hi", "on", "middle"),
    (cy) => cube(x - 12, cy + 2, 11) + cube(x + 12, cy + 2, 11),
    (cy) => [0, 1, 2].map((k) => brick(x - 16, cy - 15 + k * 10, 28, 6, "acc", 4)).join(""),
    (cy) => [0, 1, 2, 3, 4].map((k) => plate(x, cy + 4 - k * 6, 24, 3, "acc")).join(""),
    (cy) => [8, 22, 12].map((h, k) => cube(x - 16 + k * 16, cy + 6, 8, h, k === 1 ? "acc" : "dim")).join(""),
    (cy) => brick(x - 17, cy - 12, 30, 20, "acc") + text(x - 2, cy + 2, "Aa", "on", "middle"),
  ];
  // The dashed frame marks what happens again for every new token.
  let body = `<rect class="ring" x="8" y="${y(2) - 40}" width="318" height="${y(5) - y(2) + 76}"/>`;
  steps.forEach(([title, detail], i) => {
    const again = i > 1 ? " twice" : "", t = f([0, 0.5, 1, 1.4, 1.8, 2.2][i]);
    if (i) body += wire([[x, y(i - 1) + 22], [x, y(i) - 26]], { flow: false }) + `<circle class="run${i > 2 ? again : ""}" style="--t:${f(t - 0.28)}" cx="${x}" cy="${y(i - 1) + 24}" r="4"/>`;
    body += part(i, i % 2 ? 6 : -6, 0, `<g class="step${again}" style="--t:${t}">` + plate(x, y(i), 34, 8) + glyph[i](y(i) - 4) +
      `<rect class="badge" x="14" y="${y(i) - 9}" width="17" height="17"/>` + text(22.5, y(i) + 3, i + 1, "badge-n", "middle") +
      "</g>" + note(108, y(i) - 3, title, detail));
  });
  body += wire([[296, y(5)], [340, y(5)], [340, y(2)], [296, y(2)]], { flow: false }) + `<circle class="run back" style="--t:2.45" cx="296" cy="${y(5)}" r="4"/>`;
  const mid = (y(2) + y(5)) / 2;
  body += `<g transform="translate(354 ${mid}) rotate(-90)">${text(0, 0, "again, once for each new token", "t", "middle")}</g>`;
  body = `<g class="cap">${body}</g>`;
  return svg(y(5) + 52, "How one reply is generated", "Your message is split into tokens once. Then steps 3 to 6 repeat: list the GPU work, run the layers, pick a token, turn it into text.", body, "loop");
}

/* ---------------------------------------------------------------- one transformer layer, opened */
function layer() {
  const x = 118, rail = 30;
  const block = (i, cy, inner, title, ...lines) => part(i, 10, 0, inner + note(184, cy - 4, title, ...lines));
  const slab = (cy, cls = "") => plate(x, cy, 34, 9, cls);
  const add = (cy) => `<circle class="node" cx="${rail}" cy="${cy}" r="11"/>` + text(rail, cy + 5, "+", "plus", "middle");
  let body = text(rail - 8, 16, "x goes in: 896 numbers per token", "t") +
    `<path class="spine" d="M${rail} 26V730"/><path class="flow" d="M${rail} 26V730"/>` +
    text(rail + 8, 250, "", "s");
  // First branch: attention.
  body += wire([[rail, 46], [x, 46], [x, 62]], { dot: 1.2 });
  body += block(0, 82, slab(78, "acc"), "RMSNorm", "rescales the numbers", "program: rmsnorm");
  body += wire([[x, 108], [x, 128]]);
  body += block(1, 158, cube(x - 30, 160, 13) + cube(x, 160, 13) + cube(x + 30, 160, 13) +
    text(x - 30, 182, "Q", "t", "middle") + text(x, 182, "K", "t", "middle") + text(x + 30, 182, "V", "t", "middle"),
    "Three projections", "14 Q heads, 2 K/V heads", "program: matmul_q4");
  body += wire([[x, 190], [x, 208]]);
  body += block(2, 236, slab(228) + cube(x - 8, 229, 8) + cube(x + 8, 229, 8), "Position, then cache", "K and V are kept for", "later tokens (rope_cache)");
  body += wire([[x, 258], [x, 278]]);
  body += block(3, 310, slab(308, "acc") + [-20, 0, 20].map((d) => `<path class="ray" d="M${x + d} 288L${x} 310"/>`).join(""),
    "Attention", "each token looks back at", "the tokens before it");
  body += wire([[x, 336], [x, 356]]);
  body += block(4, 380, slab(376), "Output projection", "program: matmul_q4");
  body += wire([[x, 400], [x, 418], [rail + 12, 418]], { dot: 1.2, delay: 0.6 }) + add(418) + text(rail + 18, 436, "add x back", "s");
  // Second branch: the two-layer network.
  body += wire([[rail, 452], [x, 452], [x, 466]], { dot: 1.2, delay: 1 });
  body += block(5, 486, slab(482, "acc"), "RMSNorm", "program: rmsnorm");
  body += wire([[x, 508], [x, 524]]);
  body += block(6, 552, cube(x - 18, 556, 16, 18) + cube(x + 18, 556, 16, 18) +
    text(x - 18, 578, "gate", "s", "middle") + text(x + 18, 578, "up", "s", "middle"),
    "Widen", "896 → 4,864 numbers", "twice: gate and up");
  body += wire([[x, 584], [x, 598]]);
  body += block(7, 620, slab(618, "acc"), "SwiGLU", "up × a soft switch", "made from gate");
  body += wire([[x, 644], [x, 660]]);
  body += block(8, 682, slab(678), "Narrow", "4,864 → 896 numbers");
  body += wire([[x, 702], [x, 730], [rail + 12, 730]], { dot: 1.2, delay: 1.6 }) + add(730);
  body += wire([[rail, 742], [rail, 768]]) + text(rail - 8, 786, "to the next layer (24 in all)", "t");
  return svg(796, "Inside one transformer layer", "The input follows a straight path down the left. Attention and then a two-layer network each work on a copy and add their result back.", body, "layer");
}

/* ---------------------------------------------------------------- Vein: one list, many GPU threads */
function dispatch() {
  const cmds = [["7", "rmsnorm"], ["3", "matmul_q4_decode  Q"], ["3", "matmul_q4_decode  K"], ["3", "matmul_q4_decode  V"], ["8", "rope_cache"], ["30", "attention_64"]];
  let body = text(14, 16, "Pulse writes a list of commands", "t") + text(14, 30, "(the start of one layer, decoding)", "s");
  cmds.forEach(([id, name], i) => {
    body += part(i, i * 2, (i - 3) * 2, `<g class="lit" style="--t:${f(i * 0.2)}">${brick(20, 46 + i * 24, 252, 18) +
      text(30, 59 + i * 24, "#" + id, "s") + text(66, 59 + i * 24, name)}</g>`);
  });
  // One way in, three ways out. The same strokes twice, wide then narrow, leave the two walls.
  const pipes = [-46, 0, 46].map((x) => `M146 192V212C146 228 ${146 + x} 222 ${146 + x} 248`).join("");
  body += `<path class="pipe" d="${pipes}"/><path class="pipe in" d="${pipes}"/>` +
    [-46, 0, 46].map((x) => `<circle class="split" style="--t:1.4;--x:${x}px" cx="146" cy="218" r="4.5"/>`).join("") +
    note(210, 208, "one queue.submit()", "the whole list at once");
  body += text(14, 270, "The GPU runs each command in parallel", "t") + text(14, 284, "one tile = one workgroup = 4 rows", "s");
  for (let i = 0; i < 4; i++) for (let j = 0; j < 8; j++) {
    const cx = 104 + (j - i) * 22, cy = 312 + (i + j) * 12.7;
    body += `<g class="wg" style="--t:2">${cube(cx, cy, 19, 7, "")}</g>`;
  }
  body += text(346, 326, "Q weights", "s", "end") + text(346, 339, "896 rows", "s", "end") + text(346, 357, "224 tiles", "t", "end");
  body = `<g class="cap">${body}</g>`;
  return svg(466, "Vein: one command list, run in parallel on the GPU", "Pulse records commands such as matmul_q4_decode. They are submitted once. The GPU splits each into workgroups that run side by side.", body, "dispatch");
}

/* ---------------------------------------------------------------- Capillary: words in memory to WebGPU calls */
function capillary() {
  const fields = [["3", "kernel: matmul_q4_decode"], ["224 1 1", "workgroups x, y, z"], ["5 7", "5 buffers, 7 settings"], ["5 × (id, offset, size)", "scales, quants, input, …"], ["896 896 1 0 …", "width, rows, tokens, …"]];
  // --t is when each piece takes its turn, in seconds (see .cap in pulse.css).
  const lit = (t, inner) => `<g class="lit" style="--t:${t}">${inner}</g>`;
  const channel = (y, t) => `<path class="tube" d="M168 ${y}C168 ${y + 9} 172 ${y + 9} 172 ${y + 17}S168 ${y + 25} 168 ${y + 34}M192 ${y}C192 ${y + 9} 188 ${y + 9} 188 ${y + 17}S192 ${y + 25} 192 ${y + 34}"/><circle class="bead" style="--t:${t}" cx="180" cy="${y + 17}" r="5.5"/>`;
  let body = text(14, 16, "One command, as numbers in WASM memory", "t");
  fields.forEach(([v, what], i) => {
    body += part(i, (i - 2) * 3, 0, lit(i * 0.26, brick(14, 34 + i * 34, 326, 24) +
      text(24, 50 + i * 34, v, "t") + text(332, 50 + i * 34, what, "s", "end")));
  });
  body += channel(202, 1.4);
  body += text(14, 256, "capillary.js turns it into WebGPU calls", "t");
  ["setPipeline(program)", "setBindGroup(buffers, settings)", "dispatchWorkgroups(224, 1, 1)"].forEach((call, i) => {
    body += part(i + 5, 0, i * 4, lit(2 + i * 0.32, brick(34, 272 + i * 34, 286, 24) + text(46, 288 + i * 34, call)));
  });
  body += channel(372, 3.05);
  body += `<g class="gpu" style="--t:3.5">${plate(180, 438, 50, 9, "acc")}</g>` + note(240, 440, "GPU");
  body = `<g class="cap">${body}</g>`;
  return svg(480, "Capillary: from numbers in memory to WebGPU", "Each command is a short run of numbers: which program, how many workgroups, which buffers and settings. Capillary reads them and makes the matching WebGPU calls.", body, "capillary");
}

/* ---------------------------------------------------------------- GPU memory, to scale */
function memory(data) {
  const M = data.metrics;
  const weights = M.get("pulse.weights.gpu").plasma;
  const all = M.get("pulse.weights.gpu").allGpuBuffersContext4096;
  const cache = M.get("kv.bytesPerToken").value * 4096;
  const rest = all - weights - cache;
  const mb = (n) => (n / 1e6).toFixed(n < 2e7 ? 1 : 0) + " MB";
  const base = 320, k = 230 / weights;
  const bars = [[62, weights, "Model weights", "24 layers, 4-bit", "acc"], [182, cache, "KV-cache", "4,096 tokens", ""], [298, rest, "Working", "buffers", ""]];
  let body = text(14, 18, `GPU buffers: ${mb(all)} in all, drawn to scale`, "t");
  bars.forEach(([cx, bytes, name, sub, cls], i) => {
    const h = Math.max(3, bytes * k), w = 44;
    let s = box(iso(cx, base - w), 0, 0, 0, w, w, h, cls);
    if (i === 0) {
      const p = iso(cx, base - w);
      for (let l = 1; l < 24; l++) s += `<polyline class="seam" points="${points([p(0, w, (h * l) / 24), p(w, w, (h * l) / 24), p(w, 0, (h * l) / 24)])}"/>`;
    }
    body += part(i, (i - 1) * 8, -6, s + text(cx, base + 26, name, "t", "middle") + text(cx, base + 41, sub, "s", "middle") + text(cx, base - h - w - 9, mb(bytes), "t", "middle"));
  });
  return svg(372, "Where the GPU memory goes", `Model weights ${mb(weights)}, KV-cache ${mb(cache)} for 4,096 tokens, other buffers ${mb(rest)}.`, body, "memory");
}

/* ---------------------------------------------------------------- KV-cache reuse */
function kv(data) {
  const r = data.metrics.get("kv.repeat2000");
  const tok = (i, y, cls) => cube(30 + i * 30, y, 15, 15, cls);
  let body = text(14, 18, "First message: every token is computed", "t");
  for (let i = 0; i < 7; i++) body += part(i, 0, -6, tok(i, 62, "acc"));
  body += wire([[120, 78], [120, 106]]) + text(132, 96, "keys and values are saved", "s");
  body += brick(14, 116, 204, 34, "") + text(116, 137, "KV-cache on the GPU", "t", "middle");
  body += text(14, 200, "Next message begins with the same text", "t");
  for (let i = 0; i < 7; i++) body += tok(i, 244, "ghostbox");
  for (let i = 7; i < 11; i++) body += part(i, 4, 8, tok(i, 244, "acc pulse"));
  body += wire([[120, 154], [120, 180]], { dot: 1.2, dashed: true });
  body += `<path class="brace" d="M18 264v7h180v-7"/>` + text(108, 286, "already in the cache: skipped", "s", "middle");
  body += `<path class="brace" d="M228 264v7h108v-7"/>` + text(282, 286, "new: computed", "t", "middle");
  body += text(14, 320, `The same 2,000-token prompt again:`, "s") + text(14, 338, `${num(r.before)} ms before reuse, ${num(r.after)} ms with it`, "t");
  return svg(352, "KV-cache reuse", "Tokens the model has already processed are kept in the KV-cache. When the next request starts the same way, only the new tokens are computed.", body, "kv");
}

/* ---------------------------------------------------------------- Cell: split, then merge. Real output for the Qwen2.5 vocabulary. */
function bpe() {
  let body = text(14, 18, "1. Split the text into pieces", "t") + `<g class="lit" style="--t:0">${brick(14, 34, 326, 24)}${text(177, 50, "Tokenizers split words into pieces.", "", "middle")}</g>`;
  body += wire([[177, 62], [177, 84]], { flow: false });
  const rows = [[["Token", 3323], ["izers", 12230], ["␣split", 6718], ["␣words", 4244]], [["␣into", 1119], ["␣pieces", 9666], [".", 13]]];
  rows.forEach((row, r) => {
    let x = 14;
    row.forEach(([s, id], i) => {
      const w = Math.max(42, s.length * 7 + 18);
      body += part(i + r * 4, (i - 1.5) * 5, r * 6, `<g class="lit" style="--t:${f(0.5 + (i + r * 4) * 0.1)}">${brick(x, 96 + r * 56, w, 22)}${text(x + w / 2, 111 + r * 56, s, "", "middle")}</g>` + text(x + w / 2, 132 + r * 56, id, "s", "middle"));
      x += w + 14;
    });
  });
  body += text(14, 222, "2. Inside a piece, merge the best pair", "t") + text(14, 236, "“lowercase”, one merge per row", "s");
  const steps = [["l o w e r c a s e"], ["l o w er c a s e"], ["l o w er c as e"], ["l ow er c as e"], ["l ow er c ase"], ["l ower c ase"], ["l ower case"], ["lower case"]];
  steps.forEach(([s], r) => {
    const parts = s.split(" ");
    const prev = r ? steps[r - 1][0].split(" ") : parts;
    let x = 30;
    parts.forEach((p) => {
      const w = p.length * 30 - 5;
      const merged = r && !prev.includes(p);
      body += `<g class="${merged ? "join" : ""}" style="--t:${f(1.3 + r * 0.28)}">${brick(x, 252 + r * 28, w, 20, merged ? "acc" : "", 4)}${text(x + w / 2, 266 + r * 28, p, merged ? "on" : "", "middle")}</g>`;
      x += w + 5;
    });
  });
  body += wire([[12, 256], [12, 464]], { flow: false });
  body += `<g>${text(105, 488, "14772", "t out\" style=\"--t:3.6", "middle") + text(240, 488, "5638", "t out\" style=\"--t:3.6", "middle")}</g>` + text(14, 508, "Result: two token numbers", "s");
  body = `<g class="cap">${body}</g>`;
  return svg(520, "How Cell tokenizes", "The text is split into word-like pieces. Inside each piece, the highest-ranked pair of neighbours is merged again and again until no listed pair remains. The pieces left are looked up as numbers.", body, "bpe");
}

/* ---------------------------------------------------------------- what runs where in the browser */
function browser() {
  let body = `<rect class="frame" x="8" y="96" width="344" height="392"/><path class="spine" d="M8 120H352"/><rect class="badge" x="16" y="102" width="11" height="11"/>` +
    text(180, 112, "your browser tab", "t", "middle");
  body += note(14, 18, "huggingface.co", "sends the model file, once") + brick(232, 12, 96, 34, "") + text(280, 33, ".gguf", "t", "middle");
  body += wire([[280, 50], [280, 136]], { dot: 1.6 }) + text(272, 78, "284 MB", "s", "end");
  body += part(0, -8, 0, brick(22, 144, 150, 40) + note(32, 162, "Your page", "JavaScript"));
  body += part(1, 8, 0, brick(204, 144, 132, 40, "acc") + text(214, 162, "Saved copy", "on") + text(214, 176, "browser storage", "on"));
  body += wire([[96, 190], [96, 222]], { dot: 0.9 }) + wire([[268, 190], [268, 222]], { dot: 0.9, delay: 0.3 });
  body += part(2, 0, 0, brick(22, 230, 314, 40) + note(32, 248, "pulse.wasm", "Pulse and Cell, compiled to WebAssembly"));
  body += wire([[180, 276], [180, 304]], { dot: 0.9, delay: 0.5 });
  body += part(3, 0, 4, brick(22, 312, 314, 40) + note(32, 330, "capillary.js", "the only part that calls WebGPU"));
  body += wire([[180, 358], [180, 392]], { dot: 0.9, delay: 0.7 });
  body += part(4, 0, 10, plate(180, 420, 58, 10, "acc") + [0, 1, 2].flatMap((i) => [0, 1, 2].map((j) => cube(180 + (i - j) * 13, 404 + (i + j) * 7.5, 9, 6, ""))).join("") +
    note(244, 418, "GPU", "runs Vein"));
  body += text(180, 508, "Prompts and answers never leave the tab.", "t", "middle");
  return svg(520, "What runs in your browser", "The model file is downloaded from Hugging Face and saved in the browser. Your page calls pulse.wasm, which calls capillary.js, which runs the Vein programs on the GPU.", body, "browser");
}

export const FIGS = { stack, loop, layer, dispatch, capillary, memory, kv, bpe, browser };
