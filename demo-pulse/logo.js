// The Pulse logo, and the 404 drawn in the same letters. Blood fills the box and sloshes, then a pulse runs through the letters. The box never changes size.
const FILL = 1500, BEAT = 950;
const mark = document.querySelector(".mark"), still = matchMedia("(prefers-reduced-motion: reduce)");

export async function logo(onStart) {
  const img = mark?.querySelector("img");
  if (!img) return;
  const file = new DOMParser().parseFromString(await (await fetch(img.src)).text(), "image/svg+xml");
  const [, , W, H] = file.documentElement.getAttribute("viewBox").split(" ").map(Number), rule = file.querySelector("path").getAttribute("fill-rule");
  const points = file.querySelector("path").getAttribute("d").match(/[MLZ][^MLZ]*/g).map((c) => [c[0], ...(c.slice(1).match(/-?[\d.]+/g) ?? []).map(Number)]);
  const box = document.createElement("div");
  // Empty box with red letters behind; red blood with white letters in front, cut to the liquid's surface.
  box.innerHTML = `<svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" role="img" aria-label="${img.alt}"><defs><clipPath id="logo-blood"><path/></clipPath></defs><rect width="${W}" height="${H}" fill="#2a0505"/><path class="word" fill="#ff1717" fill-rule="${rule}"/><g clip-path="url(#logo-blood)"><rect width="${W}" height="${H}" fill="#ff1717"/><path class="word" fill="#fff" fill-rule="${rule}"/></g></svg>`;
  const svg = box.firstChild, words = svg.querySelectorAll(".word"), blood = svg.querySelector("clipPath path");
  const bump = (x, at, wide) => Math.exp(-(((x - at) / wide) ** 2));

  function draw(level, slosh, t, beat) {
    let top = `M0 ${H}`;
    for (let x = 0; x < W + 3; x += 3) top += `L${x} ${(level + slosh * (Math.sin(x / 11 + t / 95) + 0.5 * Math.sin(x / 5.5 - t / 70))).toFixed(2)}`;
    blood.setAttribute("d", `${top}L${W} ${H}Z`);
    const at = -30 + beat * (W + 60), on = beat > 0 && beat < 1;
    const d = points.map(([c, x, y]) => {
      if (c === "Z") return c;
      // Letters ripple while the blood moves, then get squeezed and pushed along by each pulse.
      let nx = x + slosh * 0.35 * Math.sin(y / 6 + t / 90), ny = y + slosh * 0.3 * Math.sin(x / 9 + t / 95);
      if (on) { const g = bump(x, at, 13); nx += 0.55 * (x - at) * g; ny = H / 2 + (ny - H / 2) * (1 - 0.5 * bump(x, at + 20, 11) + 0.1 * g); }
      return `${c}${nx.toFixed(2)} ${ny.toFixed(2)}`;
    }).join("");
    for (const w of words) w.setAttribute("d", d);
  }
  const rest = () => draw(-20, 0, 0, 0);

  let frame = 0, start = 0, over = false;
  function step(now) {
    const t = Math.max(0, now - start);
    if (t < FILL) {
      const p = t / FILL, drain = Math.min(1, p / 0.2), fill = Math.max(0, (p - 0.2) / 0.8);
      const level = p < 0.2 ? -8 + 52 * drain * drain : 44 - 56 * (1 - (1 - fill) ** 2.2);
      draw(level, 4.5 * Math.sin(Math.PI * Math.min(1, p * 1.02)) ** 0.7 || 0, t, 0);
    } else {
      const beats = (t - FILL) / BEAT;
      // At least one pulse, then keep going only while the pointer stays.
      if (beats >= 1 && !over && beats % 1 < 0.05) { frame = 0; return rest(); }
      draw(-20, 0, t, beats % 1);
    }
    frame = requestAnimationFrame(step);
  }
  const play = () => { if (still.matches || frame) return; start = performance.now(); frame = requestAnimationFrame(step); onStart?.(); };
  rest();
  img.replaceWith(svg);
  mark.addEventListener("pointerenter", () => { over = true; play(); });
  mark.addEventListener("pointerleave", () => { over = false; });
  play();
}
