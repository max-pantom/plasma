// The chat around app.js: panels and settings.
const $ = (id) => document.getElementById(id);
const app = $("app"), prefs = $("settings");
const store = { get(k) { try { return localStorage.getItem(k); } catch { return null; } }, set(k, v) { try { localStorage.setItem(k, v); } catch {} } };

/* settings: plain choices that move the exact numbers underneath them, kept in this browser */
const temp = $("p-temp"), topp = $("p-topp"), max = $("p-max"), seed = $("p-seed"), system = $("p-system");
const fields = { temp, topp, max, seed, system }, START = { temp: "0.7", topp: "0.8", max: "512", seed: "", system: "" };
const radios = (name) => [...prefs.querySelectorAll(`[name=${name}]`)];
function show() {
  for (const r of [temp, topp, max]) {
    r.style.setProperty("--p", `${((r.value - r.min) / (r.max - r.min)) * 100}%`);
    prefs.querySelector(`output[for=${r.id}]`).textContent = Number(r.value).toLocaleString("en-US");
  }
  for (const r of radios("tone")) r.checked = r.value === `${Number(temp.value)},${Number(topp.value)}`;
  for (const r of radios("len")) r.checked = r.value === max.value;
  const tone = radios("tone").find((r) => r.checked)?.nextElementSibling.textContent ?? "Custom";
  $("prefs-now").textContent = tone + (system.value.trim() ? ", with instructions" : "");
  store.set("pulse-chat-settings", JSON.stringify(Object.fromEntries(Object.entries(fields).map(([k, f]) => [k, f.value]))));
}
function put(values) { for (const k in fields) if (typeof values?.[k] === "string") fields[k].value = values[k]; show(); }
for (const r of radios("tone")) r.addEventListener("change", () => { [temp.value, topp.value] = r.value.split(","); show(); });
for (const r of radios("len")) r.addEventListener("change", () => { max.value = r.value; show(); });
for (const f of Object.values(fields)) f.addEventListener("input", show);
$("prefs-reset").addEventListener("click", () => put(START));
let kept = null;
try { kept = JSON.parse(store.get("pulse-chat-settings")); } catch {}
put({ ...START, ...kept });

/* panels: one open at a time; a click outside or Escape closes it */
const models = $("model-button"), setup = $("settings-button");
const popup = $("shelf"), more = $("more-btn");
const shelf = (open) => { if (open === popup.open) return; if (open) popup.showModal(); else popup.close(); };
const closePrefs = () => { if (!prefs.hidden) setup.click(); };
// app.js listens to the same buttons, so these run after it.
addEventListener("load", () => {
  // On phones app.js swaps the chat for its own model panel; the popup replaces that.
  for (const b of [models, more]) b.addEventListener("click", () => { closePrefs(); shelf(true); app.dataset.view = "chat"; models.removeAttribute("aria-expanded"); popup.querySelector('.model[aria-pressed="true"]')?.focus({ preventScroll: true }); });
  setup.addEventListener("click", () => { if (!prefs.hidden) prefs.querySelector("input:checked, input")?.focus({ preventScroll: true }); });
});
$("shelf-close").addEventListener("click", () => shelf(false));
$("prefs-close").addEventListener("click", () => { closePrefs(); setup.focus(); });
$("model-list").addEventListener("click", (e) => { if (e.target.closest(".model")) { shelf(false); if (!load.hidden) load.focus({ preventScroll: true }); } });
popup.addEventListener("click", (e) => { if (e.target === popup) shelf(false); });
document.addEventListener("pointerdown", (e) => {
  if (e.target.closest("dialog") || !e.target.isConnected) return;
  if (!e.target.closest("#settings, #settings-button") && getComputedStyle(prefs).position === "absolute") closePrefs();
});

/* While a model is waiting to be downloaded or loaded, the window offers it and a way to the others. */
const stage = $("stage"), title = $("stage-title"), load = $("load-btn");
function offer() {
  const hide = stage.hidden || load.hidden;
  if (more.hidden !== hide) more.hidden = hide; // writing the same value would set off the observer again
  app.classList.toggle("picking", !more.hidden && title.textContent === $("model-button-name").textContent);
}
new MutationObserver(offer).observe(stage, { attributes: true, attributeFilter: ["hidden"], childList: true, subtree: true });
offer();

/* The popup says once which model is tested, so its rows do not each repeat it. */
const list = $("model-list");
function trim() { for (const u of list.querySelectorAll(".model-use")) if (u.textContent.endsWith(" Not tested yet.")) u.textContent = u.textContent.slice(0, -16); }
new MutationObserver(trim).observe(list, { childList: true });
trim();
