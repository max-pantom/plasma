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
