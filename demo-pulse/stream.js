// The footer bloodstream: one vessel crosses the page and a branch leaves it for every page on the site.
// Widths follow Murray's law, as in real vessels: the cube of a vessel's radius is the sum of the cubes of its branches.
const host = document.querySelector(".stream"), NS = "http://www.w3.org/2000/svg";
const still = matchMedia("(prefers-reduced-motion: reduce)");
if (host) {
  const links = [...host.querySelectorAll("a")], svg = host.insertBefore(document.createElementNS(NS, "svg"), links[0]);
  svg.setAttribute("aria-hidden", "true");
  let routes = [], cells = [], frame = 0, last = 0, next = 0, visible = false, width = 0, hot = -1, turn = 0;
  const make = (tag, attrs) => { const n = document.createElementNS(NS, tag); for (const k in attrs) n.setAttribute(k, attrs[k]); svg.append(n); return n; };

  function build() {
    const W = host.clientWidth;
    if (!W || W === width) return;
    width = W;
    const tall = W < 760, n = links.length, H = tall ? 560 : 340, long = tall ? H : W, across = tall ? W : H;
    host.style.setProperty("--h", H + "px"); host.classList.add("on");
    svg.replaceChildren(); svg.setAttribute("viewBox", `0 0 ${W} ${H}`); cells = []; hot = -1;
    let seed = 11;
    const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
    const at = (s, t) => (tall ? [t, s] : [s, t]), mid = across / 2, R = tall ? 6 : 8;
    const trunk = (s) => mid + Math.sin(s / (tall ? 70 : 150) + 0.6) * across * 0.045 + Math.sin(s / 47 + 2) * 3;
    const f = (p) => p.map((v) => v.toFixed(1)).join(" ");
    // points: [s, t, radius]
    const tube = (pts) => {
      const a = [], b = [];
      pts.forEach((p, i) => {
        const q = pts[Math.max(0, i - 1)], r = pts[Math.min(pts.length - 1, i + 1)], dx = r[0] - q[0], dy = r[1] - q[1], l = Math.hypot(dx, dy) || 1;
        a.push(f(at(p[0] - (dy / l) * p[2], p[1] + (dx / l) * p[2]))); b.push(f(at(p[0] + (dy / l) * p[2], p[1] - (dx / l) * p[2])));
      });
      make("path", { class: "vessel", d: `M${a.join("L")}L${b.reverse().join("L")}z` });
    };
    const twig = (s, t, angle, size, w) => {
      if (size < 9) return;
      const pts = [f(at(s, t))], bend = (rnd() - 0.5) * 0.25;
      let forkAt = 0.45 + rnd() * 0.3;
      for (let u = 0; u < size; u += 6) {
        angle += bend * 0.5 + (rnd() - 0.5) * 0.22; s += Math.cos(angle) * 6; t += Math.sin(angle) * 6; pts.push(f(at(s, t)));
        if (u / size > forkAt) { forkAt = 2; twig(s, t, angle + (rnd() < 0.5 ? 1 : -1) * (0.5 + rnd() * 0.4), size * 0.6, w * 0.8); }
      }
      make("path", { class: "twig", d: "M" + pts.join("L"), "stroke-width": w.toFixed(2) });
    };
    const gap = long / (n + 0.6), leaf = R / Math.cbrt(n), branches = [], line = [];
    links.forEach((a, i) => {
      const side = i % 2 ? 1 : -1, last = i === n - 1;
      const s0 = gap * (i + 0.25), s1 = Math.min(long - (tall ? 24 : 60), gap * (i + 1));
      const half = a.offsetWidth / 2 + 14, t1 = tall ? (side < 0 ? Math.max(half, W * 0.17) : Math.min(W - half, W * 0.83)) : mid + side * H * (0.3 + 0.07 * ((i * 7) % 3) / 2);
      const t0 = trunk(s0), P = [[s0, t0], [s0 + gap * 0.5, trunk(s0 + gap * 0.5)], [s1 - gap * 0.02, t0 + (t1 - t0) * 0.35], [s1, t1]], pts = [];
      const phase = rnd() * 6;
      for (let k = 0; k <= 36; k++) {
        const u = k / 36, v = 1 - u, c = [v * v * v, 3 * v * v * u, 3 * v * u * u, u * u * u], wob = Math.sin(u * Math.PI) * Math.sin(u * 9 + phase) * 4;
        pts.push([c[0] * P[0][0] + c[1] * P[1][0] + c[2] * P[2][0] + c[3] * P[3][0] + wob, c[0] * P[0][1] + c[1] * P[1][1] + c[2] * P[2][1] + c[3] * P[3][1] + wob * 0.5, leaf * (1 - 0.35 * u)]);
      }
      branches.push({ s0, pts, side });
      const [x, y] = at(s1, t1); a.style.left = x + "px"; a.style.top = y + "px";
      if (last) line.end = s0;
    });
    const radius = (s) => { let left = n; for (const b of branches) left -= Math.min(1, Math.max(0, (s - b.s0) / (gap * 0.5))); return R * Math.cbrt(Math.max(left, 0.02) / n); };
    for (let s = -10; s <= line.end + gap * 0.5; s += 6) line.push([s, trunk(s), radius(s)]);
    for (const b of branches) for (const k of [9, 16, 23, 29]) { const p = b.pts[k], q = b.pts[k + 1]; twig(p[0], p[1], Math.atan2(q[1] - p[1], q[0] - p[0]) + (rnd() < 0.5 ? 1 : -1) * (0.6 + rnd() * 0.5), 24 + rnd() * 50, 1.5); }
    for (let s = gap * 0.1; s < line.end; s += gap * 0.33) twig(s, trunk(s), (rnd() < 0.5 ? 1 : -1) * (0.6 + rnd() * 0.5), 30 + rnd() * 55, 1.6);
    tube(line); for (const b of branches) tube(b.pts);
    routes = branches.map((b) => {
      const pts = line.filter((p) => p[0] < b.s0).concat(b.pts), path = make("path", { class: "route", pathLength: 1, d: "M" + pts.map((p) => f(at(p[0], p[1]))).join("L") });
      return { path, len: path.getTotalLength() };
    });
  }

  const send = (i) => { const el = make("rect", { width: 5, height: 5, x: -9, y: -9 }); cells.push({ el, r: routes[i], at: 0, v: 0.85 + Math.random() * 0.3 }); };
  const tick = (now) => {
    const dt = Math.min(0.05, (now - last) / 1000), t = (now % 1100) / 1100; last = now;
    // Blood moves in beats: fast just after one, slow before the next.
    const beat = 0.45 + 1.5 * Math.exp(-t * 4) * Math.min(1, t * 20);
    if (now > next && cells.length < 40) { send(hot >= 0 ? hot : (turn = (turn + 4) % routes.length)); next = now + (hot >= 0 ? 170 : 420); }
    cells = cells.filter((c) => {
      c.at += dt * 260 * beat * c.v;
      if (c.at > c.r.len) { c.el.remove(); return false; }
      const p = c.r.path.getPointAtLength(c.at); c.el.setAttribute("x", p.x - 2.5); c.el.setAttribute("y", p.y - 2.5); return true;
    });
    frame = visible && !still.matches && !document.hidden ? requestAnimationFrame(tick) : 0;
  };
  const wake = () => { if (!frame && visible && !still.matches && !document.hidden) { last = performance.now(); frame = requestAnimationFrame(tick); } };
  links.forEach((a, i) => {
    const on = () => { hot = i; routes[i]?.path.classList.add("on"); }, off = () => { if (hot === i) hot = -1; routes[i]?.path.classList.remove("on"); };
    a.addEventListener("pointerenter", on); a.addEventListener("focus", on); a.addEventListener("pointerleave", off); a.addEventListener("blur", off);
  });
  build(); document.fonts?.ready.then(() => { width = 0; build(); });
  new ResizeObserver(build).observe(host);
  new IntersectionObserver(([e]) => { visible = e.isIntersecting; wake(); }).observe(host);
  document.addEventListener("visibilitychange", wake); still.addEventListener("change", wake);
}
