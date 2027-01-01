// Code-made isometric line art: a model drawn as one plate per layer.
const C = Math.cos(Math.PI / 6);
const f = (n: number) => Math.round(n * 10) / 10;

type Point = [number, number];
const p = (x: number, y: number, z = 0): Point => [(x - y) * C, (x + y) * 0.5 - z];
const points = (list: Point[]) => list.map(([x, y]) => `${f(x)},${f(y)}`).join(" ");
const poly = (list: Point[], cls: string) => `<polygon points="${points(list)}" class="${cls}"/>`;
const line = (a: Point, b: Point, cls: string) => `<line x1="${f(a[0])}" y1="${f(a[1])}" x2="${f(b[0])}" y2="${f(b[1])}" class="${cls}"/>`;

const box = (z: number, w: number, h: number) =>
  `<g class="box">` +
  poly([p(0, w, z), p(w, w, z), p(w, w, z + h), p(0, w, z + h)], "e fl") +
  poly([p(w, 0, z), p(w, w, z), p(w, w, z + h), p(w, 0, z + h)], "e fr") +
  poly([p(0, 0, z + h), p(w, 0, z + h), p(w, w, z + h), p(0, w, z + h)], "e ft") + "</g>";

// The thickness follows the download size. "settled" closes the gaps between plates into a solid block.
function stack(bytes: number, layers: number) {
  const h = 56 + 60 * Math.sqrt(bytes / 1e9);
  const w = 92, pad = 8, step = h / layers, thick = step * 0.7;
  let ghost = poly([p(0, 0, h), p(w, 0, h), p(w, w, h), p(0, w, h)], "ghost") +
    ([[w, 0], [w, w], [0, w]] as Point[]).map(([x, y]) => line(p(x, y, 0), p(x, y, h), "ghost")).join("") +
    poly([p(0, 0), p(w, 0), p(w, w), p(0, w)], "ghost");
  for (let i = 1; i < layers; i++) ghost += `<polyline class="rung" points="${points([p(0, w, i * step), p(w, w, i * step), p(w, 0, i * step)])}"/>`;
  let plates = "";
  // --drop closes the gap under this plate, and every gap below it.
  for (let i = 0; i < layers; i++) plates += `<g class="plate" style="--drop:${f(i * (step - thick))}px">${box(i * step, w, thick)}</g>`;
  const half = w * C;
  return `<svg class="iso stack" viewBox="${f(-half - pad)} ${f(-h - pad)} ${f(half * 2 + pad * 2)} ${f(h + w + pad * 2)}" aria-hidden="true">` +
    `<g class="outline">${ghost}</g>${plates}</svg>`;
}

/** Draws the model into `host` (once per model) and fills as many plates as `fraction` says have arrived. */
export function paintStack(host: HTMLElement, model: { id: string; downloadBytes: number; layers: number }, fraction: number, settled = false) {
  if (host.dataset.key !== model.id) {
    host.dataset.key = model.id;
    host.innerHTML = stack(model.downloadBytes, model.layers);
  }
  const svg = host.firstElementChild!;
  const plates = svg.querySelectorAll(".plate");
  const on = fraction >= 1 ? plates.length : Math.floor(Math.max(0, fraction) * plates.length);
  plates.forEach((plate, i) => plate.classList.toggle("on", i < on));
  svg.classList.toggle("full", on === plates.length);
  svg.classList.toggle("settled", settled);
}

/** The running model, small, for the status bar. Two copies: the second one flashes as tokens arrive. */
export function coreMarks() {
  let boxes = "";
  for (let i = 0; i < 4; i++) boxes += box(i * 4, 12, 2.6);
  const mark = `<svg class="iso core-mark" viewBox="-11.5 -16 23 29" aria-hidden="true">${boxes}</svg>`;
  return mark + mark;
}
