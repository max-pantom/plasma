// The lines behind the chat. A drop leaves along one for every piece of text the model writes, a wave leaves along all of
// them when a download starts, and each keystroke in the message box sends one pulse up.
const CENTRE = [715, 720];
const ENDS = [[120, -28], [505, 0, 1], [838, 335, 1], [1245, 0, 1], [1560, 166], [1560, 683], [1560, 1036], [1112, 1212], [755, 1070, 1], [468, 1140], [-60, 1142], [-60, 778], [255, 540, 1]];

export function mountRays(host: HTMLElement) {
  const NS = "http://www.w3.org/2000/svg";
  const still = matchMedia("(prefers-reduced-motion: reduce)");
  let seed = 5;
  const random = () => (seed = (seed * 16807) % 2147483647) / 2147483647 - 0.5;

  const lines = ENDS.map(([x, y, tip]) => {
    // Lines that leave by the sides carry on far enough for very wide windows.
    if (!tip && (x >= 1560 || x <= -60)) {
      const k = (x > 0 ? 1500 : -1500) / (x - CENTRE[0]);
      [x, y] = [CENTRE[0] + (x - CENTRE[0]) * k, CENTRE[1] + (y - CENTRE[1]) * k];
    }
    const dx = x - CENTRE[0], dy = y - CENTRE[1], length = Math.hypot(dx, dy), n = Math.round(length / 9);
    const points = Array.from({ length: n + 1 }, (_, i) => {
      const u = i / n, j = i && i < n ? random() * 1.5 : 0;
      return `${(CENTRE[0] + dx * u - (dy / length) * j).toFixed(1)} ${(CENTRE[1] + dy * u + (dx / length) * j).toFixed(1)}`;
    });
    const angle = (Math.atan2(dy, dx) * 180) / Math.PI;
    return `<path d="M${points.join("L")}"/>` + (tip ? `<polygon class="tip" points="0,0 -16,-9 -16,9" transform="translate(${x} ${y}) rotate(${angle.toFixed(1)})"/>` : "");
  }).join("");
  host.innerHTML = `<div class="field"><svg width="1512" height="1220" viewBox="0 0 1512 1220" aria-hidden="true">${lines}</svg></div>`;

  const svg = host.querySelector("svg")!;
  const paths = [...svg.querySelectorAll("path")];
  const drops: { el: SVGRectElement; path: SVGPathElement; length: number; at: number }[] = [];
  let turn = 0, frame = 0, last = 0, busy = 0, key = 0;

  const step = (now: number) => {
    const dt = Math.min(0.05, (now - last) / 1000);
    last = now;
    for (const d of [...drops]) {
      d.at += dt * 420;
      if (d.at > d.length) { d.el.remove(); drops.splice(drops.indexOf(d), 1); continue; }
      const point = d.path.getPointAtLength(d.at);
      d.el.setAttribute("x", String(point.x - 3));
      d.el.setAttribute("y", String(point.y - 3));
    }
    frame = drops.length ? requestAnimationFrame(step) : 0;
  };
  const drop = () => {
    if (still.matches || document.hidden || drops.length > 60) return;
    const path = paths[(turn = (turn + 5) % paths.length)], el = document.createElementNS(NS, "rect");
    const start = path.getPointAtLength(0);
    for (const [name, value] of Object.entries({ width: 6, height: 6, x: start.x - 3, y: start.y - 3 })) el.setAttribute(name, String(value));
    svg.append(el);
    drops.push({ el, path, length: path.getTotalLength(), at: 0 });
    if (!frame) { last = performance.now(); frame = requestAnimationFrame(step); }
  };
  // A heartbeat through every line at once: a strong beat, then a softer one.
  const wave = (power: number) => {
    if (still.matches) return;
    for (const [delay, width] of [[0, power], [260, power * 0.6]]) for (const path of paths) {
      const p = path.cloneNode() as SVGPathElement;
      p.setAttribute("class", "wave");
      p.setAttribute("pathLength", "1");
      p.style.strokeWidth = String(width);
      svg.append(p);
      p.animate([{ strokeDashoffset: 0.3, opacity: 1 }, { opacity: 1, offset: 0.7 }, { strokeDashoffset: -1, opacity: 0 }],
        { duration: 1300, delay, easing: "cubic-bezier(.2,.6,.4,1)", fill: "both" }).finished.then(() => p.remove());
    }
  };
  const ups = [1, 4, 0, 3, 11, 2].map((i) => paths[i]);
  const onInput = (e: Event) => {
    if ((e.target as Element).id !== "prompt" || still.matches) return;
    busy = Date.now();
    const path = ups[key++ % ups.length], p = path.cloneNode() as SVGPathElement, length = path.getTotalLength();
    p.setAttribute("class", "wave stroke");
    p.style.strokeDasharray = `70 ${length + 70}`;
    svg.append(p);
    p.animate([{ strokeDashoffset: 70 }, { strokeDashoffset: -length }], { duration: length / 1.1, easing: "linear", fill: "both" }).finished.then(() => p.remove());
  };
  const onClick = (e: Event) => { if ((e.target as Element).closest("#load-btn")) wave(9); };
  document.addEventListener("input", onInput);
  document.addEventListener("click", onClick);
  const writing = new MutationObserver((changes) => {
    const answering = document.getElementById("stop")?.hidden === false;
    if (answering && changes.some((c) => (c.target instanceof Element ? c.target : c.target.parentElement)?.closest("#transcript"))) { busy = Date.now(); drop(); }
  });
  writing.observe(document.body, { childList: true, subtree: true, characterData: true });
  const idle = setInterval(() => { if (Date.now() - busy > 1500) drop(); }, 1400);

  return () => {
    document.removeEventListener("input", onInput);
    document.removeEventListener("click", onClick);
    writing.disconnect();
    clearInterval(idle);
    cancelAnimationFrame(frame);
    host.replaceChildren();
  };
}
