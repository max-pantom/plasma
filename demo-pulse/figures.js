// Code-made isometric line art (30 degrees, y down, z up), after the Primitive 8 explainer style.
const C = Math.cos(Math.PI / 6);
const f = (n) => Math.round(n * 10) / 10;

export function iso(ox, oy, yaw = 0) {
  const r = (yaw * Math.PI) / 180, cy = Math.cos(r), sy = Math.sin(r);
  return (x, y, z = 0) => {
    const xr = x * cy - y * sy, yr = x * sy + y * cy;
    return [ox + (xr - yr) * C, oy + (xr + yr) * 0.5 - z];
  };
}
export const points = (a) => a.map(([x, y]) => `${f(x)},${f(y)}`).join(" ");
export const poly = (a, cls) => `<polygon points="${points(a)}" class="${cls}"/>`;
export const line = (a, b, cls) => `<line x1="${f(a[0])}" y1="${f(a[1])}" x2="${f(b[0])}" y2="${f(b[1])}" class="${cls}"/>`;

export function box(p, x, y, z, w, d, h, cls = "") {
  const q = (a, b, c) => p(x + a, y + b, z + c);
  return `<g class="box ${cls}">` +
    poly([q(0, d, 0), q(w, d, 0), q(w, d, h), q(0, d, h)], "e fl") +
    poly([q(w, 0, 0), q(w, d, 0), q(w, d, h), q(w, 0, h)], "e fr") +
    poly([q(0, 0, h), q(w, 0, h), q(w, d, h), q(0, d, h)], "e ft") + "</g>";
}

const label = ([ax, ay], text, sub, tx, ty, side = 1) =>
  `<g class="lab"><polyline points="${f(ax)},${f(ay)} ${f(tx - side * 14)},${f(ty)} ${f(tx)},${f(ty)}"/>` +
  `<circle cx="${f(ax)}" cy="${f(ay)}" r="2.2"/>` +
  `<text x="${f(tx + side * 6)}" y="${f(ty)}" text-anchor="${side > 0 ? "start" : "end"}">` +
  `<tspan class="t" dy="-0.15em">${text}</tspan><tspan class="s" x="${f(tx + side * 6)}" dy="1.35em">${sub}</tspan></text></g>`;

const part = (i, dy, inner) => `<g class="part" style="--dy:${f(dy)}px;--i:${i}">${inner}</g>`;

/**
 * A model drawn as a slab: the thickness is its download size. While it arrives, the
 * solid part rises inside the dashed outline.
 */
export function slab(bytes, fraction = 1, { large = false } = {}) {
  const gb = bytes / 1e9;
  const h = large ? 14 + gb * 24 : 3 + gb * 7;
  const w = large ? 92 : 20, pad = large ? 6 : 2;
  const p = iso(0, 0, 0);
  const layers = Math.max(1, Math.round(h / (large ? 7 : 40)));
  let ghost = "";
  if (fraction < 1) {
    const top = [p(0, 0, h), p(w, 0, h), p(w, w, h), p(0, w, h)];
    ghost = poly(top, "ghost") + [[w, 0], [w, w], [0, w]].map(([x, y]) => line(p(x, y, 0), p(x, y, h), "ghost")).join("") +
      poly([p(0, 0, 0), p(w, 0, 0), p(w, w, 0), p(0, w, 0)], "ghost");
  }
  let body = "";
  const filled = h * Math.min(1, Math.max(0, fraction));
  if (filled > 0.2) {
    body = box(p, 0, 0, 0, w, w, filled);
    // Layer lines: a model is a stack of layers.
    for (let i = 1; i < layers; i++) {
      const z = (h * i) / layers;
      if (z < filled) body += `<polyline class="seam" points="${points([p(0, w, z), p(w, w, z), p(w, 0, z)])}"/>`;
    }
  }
  const half = w * C;
  return `<svg class="iso slab" viewBox="${f(-half - pad)} ${f(-h - pad)} ${f(half * 2 + pad * 2)} ${f(h + w + pad * 2)}" aria-hidden="true">${body}${ghost}</svg>`;
}

/**
 * The same slab, large and built from the model's own layers: one plate each. Plates drop into
 * place as fillStack() is told more has arrived; "settled" closes the gaps into a solid block.
 */
export function stackSlab(bytes, layers) {
  const h = 56 + 60 * Math.sqrt(bytes / 1e9);
  const w = 92, pad = 8, step = h / layers, thick = step * 0.7;
  const p = iso(0, 0, 0);
  const corner = [[w, 0], [w, w], [0, w]];
  let ghost = poly([p(0, 0, h), p(w, 0, h), p(w, w, h), p(0, w, h)], "ghost") +
    corner.map(([x, y]) => line(p(x, y, 0), p(x, y, h), "ghost")).join("") +
    poly([p(0, 0, 0), p(w, 0, 0), p(w, w, 0), p(0, w, 0)], "ghost");
  for (let i = 1; i < layers; i++) ghost += `<polyline class="rung" points="${points([p(0, w, i * step), p(w, w, i * step), p(w, 0, i * step)])}"/>`;
  let plates = "";
  for (let i = 0; i < layers; i++) {
    // --drop closes the gap under this plate, and every gap below it.
    plates += `<g class="plate" style="--drop:${f(i * (step - thick))}px">${box(p, 0, 0, i * step, w, w, thick)}</g>`;
  }
  const half = w * C;
  return `<svg class="iso stack" viewBox="${f(-half - pad)} ${f(-h - pad)} ${f(half * 2 + pad * 2)} ${f(h + w + pad * 2)}" aria-hidden="true">` +
    `<g class="outline">${ghost}</g>${plates}</svg>`;
}

export function fillStack(svg, fraction) {
  const plates = svg.querySelectorAll(".plate");
  const on = fraction >= 1 ? plates.length : Math.floor(Math.max(0, fraction) * plates.length);
  plates.forEach((plate, i) => plate.classList.toggle("on", i < on));
  svg.classList.toggle("full", on === plates.length);
}

/** The running model, small, for the status bar. */
export function coreMark() {
  const p = iso(0, 0, 0);
  let s = "";
  for (let i = 0; i < 4; i++) s += box(p, 0, 0, i * 4, 12, 12, 2.6);
  return `<svg class="iso core-mark" viewBox="-11.5 -16 23 29" aria-hidden="true">${s}</svg>`;
}

/** The stack: your words go down through four parts to the GPU, and come back as words. */
function stack() {
  const p = iso(250, 250, 0);
  const W = 150, gap = 56;
  const layers = [
    ["Vein", "GPU kernels in WGSL", 14, "acc"],
    ["Capillary", "thin JavaScript bridge", 8, ""],
    ["Pulse", "engine, Blood to WASM", 30, ""],
    ["Cell", "tokenizer: text to tokens", 16, ""],
  ];
  let s = box(p, -18, -18, -46, W + 36, W + 36, 16, "dim") +
    label(p(W + 18, -18, -38), "your GPU", "does the arithmetic", 430, 384);
  let z = 0;
  layers.forEach(([name, sub, h, cls], i) => {
    let inner = box(p, 0, 0, z, W, W, h, cls);
    // What each part does, drawn on its top face.
    if (name === "Vein") for (let a = 1; a < 6; a++) inner += line(p((W / 6) * a, 0, z + h), p((W / 6) * a, W, z + h), "seam") + line(p(0, (W / 6) * a, z + h), p(W, (W / 6) * a, z + h), "seam");
    if (name === "Capillary") for (let a = 1; a < 5; a++) inner += line(p(0, (W / 5) * a, z + h), p(W, (W / 5) * a, z + h), "seam");
    if (name === "Cell") for (let a = 0; a < 4; a++) inner += box(p, 16 + a * 32, 60, z + h, 24, 24, 10, "acc");
    if (name === "Pulse") inner += `<polyline class="beat" points="${points([[0, 75], [45, 75], [58, 45], [78, 110], [92, 60], [100, 75], [150, 75]].map(([x, y]) => p(x, y, z + h)))}"/>`;
    s += part(i, -i * gap, inner + label(p(W, 0, z + h / 2), name, sub, 430, p(W, 0, z + h / 2)[1] - 4));
    z += h + 6;
  });
  // What is still to come floats well above, small and in outline only.
  const small = 56, in_ = (W - small) / 2;
  [["native Vein on Metal", "planned, written by us"], ["Infusion", "step 4, planned"], ["Stem", "step 3, planned"]].forEach(([name, sub], n) => {
    const top = z + 92 + n * 40, i = layers.length + n;
    s += part(i, -(layers.length - 1) * gap, box(p, in_, in_, top, small, small, 8, "ghostbox") +
      label(p(in_ + small, in_, top + 4), name, sub, 430, p(in_ + small, in_, top + 4)[1] - 4));
  });
  return s;
}

/** A closed loop on your device; one file comes in, nothing you type goes out. */
function device() {
  const p = iso(300, 130, 0);
  const tray = box(p, 0, 0, -16, 220, 180, 16) +
    `<polygon class="hid" points="${points([p(8, 8, 0), p(212, 8, 0), p(212, 172, 0), p(8, 172, 0)])}"/>`;
  const item = (i, x, y, w, d, h, cls, name, sub, lx, ly, side) =>
    part(i, -10 - i * 5, box(p, x, y, 0, w, d, h, cls) + label(p(x + (side > 0 ? w : 0), y + (side > 0 ? 0 : d), h), name, sub, lx, ly, side));
  const out = iso(96, 96, 0);
  return tray +
    item(0, 24, 26, 62, 62, 46, "acc", "model", "saved in this browser", 140, 172, -1) +
    item(1, 128, 30, 66, 50, 8, "", "your words", "prompt", 452, 112, 1) +
    item(2, 124, 108, 66, 50, 8, "", "the answer", "made here", 480, 292, 1) +
    part(3, -8, box(out, 0, 0, 0, 40, 40, 22, "ghostbox") + label(out(0, 40, 22), "Hugging Face", "sends the file once", 86, 40, 1)) +
    `<path class="flow" d="M ${points([out(40, 40, 0)])} L ${points([p(30, 50, 46)])}"/>`;
}

const FIGURES = {
  stack: { svg: stack, title: "The Plasma stack", desc: "An exploded stack above your GPU: Cell the tokenizer, Pulse the engine, Capillary the JavaScript bridge and Vein the GPU kernels. Outlined above them, not built yet: Stem, Infusion and a native Vein on Metal." },
  device: { svg: device, title: "Everything stays on your device", desc: "A tray standing for your device holds the saved model, your prompt and the answer. One dashed arrow brings the model file in from Hugging Face. Nothing leaves." },
};

export function mountFigures() {
  for (const host of document.querySelectorAll("[data-fig]")) {
    const fig = FIGURES[host.dataset.fig];
    const id = "fig-" + host.dataset.fig;
    host.innerHTML = `<svg class="iso" role="img" aria-labelledby="${id}-t ${id}-d"><title id="${id}-t">${fig.title}</title><desc id="${id}-d">${fig.desc}</desc><g class="art">${fig.svg()}</g></svg>`;
    host.addEventListener("click", () => host.closest("figure").classList.toggle("is-open"));
  }
  const fit = () => {
    for (const svg of document.querySelectorAll("[data-fig] svg")) {
      const b = svg.querySelector(".art").getBBox();
      if (b.width) svg.setAttribute("viewBox", `${f(b.x - 16)} ${f(b.y - 26)} ${f(b.width + 32)} ${f(b.height + 40)}`);
    }
  };
  fit();
  document.fonts?.ready.then(fit);
  return fit;
}
