// The lines behind the page. They start behind the chat; a drop leaves along one for every piece of text the model writes, and a wave leaves along all of them when a download starts.
import { logo } from "./logo.js";
const C = [715, 720], W = 1512;
const ENDS = [[120, -28], [505, 0, 1], [838, 335, 1], [1245, 0, 1], [1560, 166], [1560, 683], [1560, 1036], [1112, 1212], [755, 1070, 1], [468, 1140], [-60, 1142], [-60, 778], [255, 540, 1]];
// Lines that leave by the sides carry on far enough for very wide windows.
for (const e of ENDS) if (!e[2] && (e[0] >= 1560 || e[0] <= -60)) { const k = (e[0] > 0 ? 1500 : -1500) / (e[0] - C[0]); e[0] = C[0] + (e[0] - C[0]) * k; e[1] = C[1] + (e[1] - C[1]) * k; }
const TAGS = [["vein", "vein.html", 0, 146], ["cell", "cell.html", 4, 225], ["capillary", "capillary.html", 6, 978], ["pulse", "pulse.html", 10, 1040]];
const host = document.querySelector(".rays");
const still = matchMedia("(prefers-reduced-motion: reduce)");
let seed = 5;
const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647) - 0.5;
const here = (location.pathname.split("/").pop() || "index").replace(/\.html$/, "") + ".html"; // the live site drops .html
if (host) {
  const svg = ENDS.map(([x, y, tip]) => {
    const dx = x - C[0], dy = y - C[1], len = Math.hypot(dx, dy), n = Math.round(len / 9);
    const pts = Array.from({ length: n + 1 }, (_, i) => { const u = i / n, j = i && i < n ? rnd() * 1.5 : 0; return `${(C[0] + dx * u - (dy / len) * j).toFixed(1)} ${(C[1] + dy * u + (dx / len) * j).toFixed(1)}`; });
    const a = (Math.atan2(dy, dx) * 180) / Math.PI;
    return `<path d="M${pts.join("L")}"/>` + (tip ? `<polygon class="tip" points="0,0 -16,-9 -16,9" transform="translate(${x} ${y}) rotate(${a.toFixed(1)})"/>` : "");
  }).join("");
  host.innerHTML = `<div class="field"><svg width="${W}" height="1220" viewBox="0 0 ${W} 1220" aria-hidden="true">${svg}</svg>` + TAGS.filter((t) => t[1] !== here).map(([name, href, ray, y]) => {
    const [ex, ey] = ENDS[ray], x = C[0] + ((ex - C[0]) * (y - C[1])) / (ey - C[1]);
    return `<a class="tag" href="/${href}" style="left:${x.toFixed(0)}px;top:${y}px;rotate:${{ vein: -17.7, cell: 15.9, capillary: 20.5, pulse: -28 }[name]}deg">${name}</a>`;
  }).join("") + "</div>";
  const root = host.querySelector("svg"), paths = [...root.querySelectorAll("path")], drops = [];
  let tint = ""; // the colour of the icon being pointed at; each pulse keeps the one it left with
  let turn = 0, frame = 0, last = 0, fast = 0;
  const step = (now) => {
    const dt = Math.min(0.05, (now - last) / 1000); last = now;
    for (const d of [...drops]) {
      d.at += dt * (fast ? 840 : 420);
      if (d.at > d.len) { d.el.remove(); drops.splice(drops.indexOf(d), 1); continue; }
      const p = d.path.getPointAtLength(d.at);
      d.el.setAttribute("x", p.x - 3); d.el.setAttribute("y", p.y - 3);
    }
    frame = drops.length ? requestAnimationFrame(step) : 0;
  };
  const drop = () => {
    if (still.matches || document.hidden || scrollY > 1300 || drops.length > 60) return;
    const path = paths[(turn = (turn + 5) % paths.length)], el = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    el.setAttribute("width", 6); el.setAttribute("height", 6); el.style.fill = tint;
    const p0 = path.getPointAtLength(0); el.setAttribute("x", p0.x - 3); el.setAttribute("y", p0.y - 3); root.append(el);
    drops.push({ el, path, len: path.getTotalLength(), at: 0 });
    if (!frame) { last = performance.now(); frame = requestAnimationFrame(step); }
  };
  // A heartbeat through every line at once: a strong beat, then a softer one.
  const wave = (power) => {
    if (still.matches) return;
    for (const [beat, w] of [[0, power], [260, power * 0.6]]) for (const path of paths) {
      const p = path.cloneNode();
      p.setAttribute("class", "wave"); p.setAttribute("pathLength", 1); p.style.strokeWidth = w; p.style.stroke = tint; root.append(p);
      p.animate([{ strokeDashoffset: 0.3, opacity: 1 }, { opacity: 1, offset: 0.7 }, { strokeDashoffset: -1, opacity: 0 }], { duration: 1300, delay: beat, easing: "cubic-bezier(.2,.6,.4,1)", fill: "both" }).finished.then(() => p.remove());
    }
    host.querySelectorAll("a").forEach((a) => a.animate([{ scale: 1 }, { scale: 1 + power / 40 }, { scale: 1 }], { duration: 360, delay: 620, easing: "ease-out" }));
  };
  document.getElementById("load-btn")?.addEventListener("click", () => wave(9));
  // The heart rate goes up while the pointer is on the page's own icon, or on the logo on the home page.
  for (const el of document.querySelectorAll(".mark, #top > .glyph, #top .marks a")) {
    let timers = [];
    const calm = () => { timers.forEach(clearInterval); if (timers.length) { fast--; tint = ""; } timers = []; };
    el.addEventListener("pointerenter", () => { if (still.matches || timers.length) return; fast++; if (el.matches(".marks a")) tint = getComputedStyle(el).getPropertyValue("--part"); wave(4); drop(); timers = [setInterval(() => wave(4), 950), setInterval(drop, 120)]; });
    el.addEventListener("pointerleave", calm); el.addEventListener("pointercancel", calm);
  }
  logo(() => { if (!document.querySelector(".mark:hover")) wave(4); }).catch(() => {});
  const log = document.getElementById("transcript");
  let busy = 0;
  if (log) new MutationObserver(() => { if (!document.getElementById("stop").hidden) { busy = Date.now(); drop(); } }).observe(log, { childList: true, subtree: true, characterData: true });
  // Typing in the full view: every keystroke sends one pulse out of the message box, along the next line that goes up.
  const ups = [1, 4, 0, 3, 11, 2].map((i) => paths[i]);
  let key = 0;
  const stroke = () => {
    if (still.matches || !document.documentElement.classList.contains("has-wide")) return;
    busy = Date.now();
    const path = ups[key++ % ups.length], p = path.cloneNode(), len = path.getTotalLength();
    p.setAttribute("class", "wave stroke"); p.style.strokeDasharray = `70 ${len + 70}`; root.append(p);
    p.animate([{ strokeDashoffset: 70 }, { strokeDashoffset: -len }], { duration: len / 1.1, easing: "linear", fill: "both" }).finished.then(() => p.remove());
  };
  document.getElementById("prompt")?.addEventListener("input", stroke);
  setInterval(() => { if (Date.now() - busy > 1500) drop(); }, 1400);
}
// The two small tags on the chat: speed of the last reply, and messages in this chat.
const tps = document.getElementById("s-tps"), left = document.querySelector(".side.l span"), right = document.querySelector(".side.r span"), chat = document.getElementById("transcript");
if (tps && left) {
  const show = () => { left.textContent = /\d/.test(tps.textContent) ? Math.round(parseFloat(tps.textContent)) : 0; right.textContent = chat.querySelectorAll(".turn").length; };
  for (const n of [tps, chat]) new MutationObserver(show).observe(n, { childList: true, subtree: true, characterData: true });
  show();
}
// Open chat makes the chat fill the window. Close, or Escape, puts it back.
const app = document.getElementById("app"), narrow = document.getElementById("narrow"), opener = document.querySelector(".open-chat");
if (app && narrow && opener) {
  let isWide = false;
  const wide = (on, now) => {
    if (on === isWide) return;
    isWide = on;
    const change = () => {
      app.parentElement.style.height = on ? app.offsetHeight + "px" : "";
      app.classList.toggle("wide", on); narrow.hidden = !on;
      const root = document.documentElement; root.classList.toggle("has-wide", on);
      root.toggleAttribute("data-shut", !on);
      const url = new URL(location.href); url.hash = on ? "chat" : ""; history.replaceState(null, "", url);
      for (const n of document.querySelectorAll(".top, .rays, .sec, footer, .hero2 > :not(.stagebox), .side")) n.inert = on;
      const log = document.getElementById("transcript"); log.scrollTop = log.scrollHeight;
      const load = document.getElementById("load-btn"), prompt = document.getElementById("prompt");
      (!on ? opener : load && !load.hidden && load.offsetParent ? load : prompt).focus({ preventScroll: true });
    };
    if (document.startViewTransition && !still.matches && !now) document.startViewTransition(change); else change();
  };
  opener.addEventListener("click", (e) => { e.preventDefault(); wide(true); });
  narrow.addEventListener("click", () => wide(false));
  document.getElementById("widen").addEventListener("click", () => wide(true));
  // Escape first stops an answer or closes a panel; only then does it leave the full view.
  let taken = false;
  addEventListener("keydown", () => { taken = !document.getElementById("stop").hidden || !document.getElementById("settings").hidden || app.classList.contains("shelf-open") || !!document.querySelector("dialog[open]"); }, true);
  addEventListener("keydown", (e) => { if (e.key === "Escape" && !taken) wide(false); });
  if (location.hash === "#chat") wide(true, true);
}
import("./stream.js");
