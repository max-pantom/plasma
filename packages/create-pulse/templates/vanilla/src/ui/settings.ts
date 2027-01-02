import { chat, type Settings } from "../core/controller";
import { DIALS, LENGTHS, TONES, dialFill, dialText, tone, toneSettings } from "../core/view";
import { $, h, memo, type Draw } from "./h";

function choices(into: string, name: string, options: typeof TONES, pick: (value: string) => void) {
  return options.map((o) => {
    const input = h("input", { type: "radio", name, value: o.value, onchange: () => pick(o.value) });
    $(into).append(h("label", {}, input, h("b", {}, o.name), h("small", {}, o.about)));
    return input;
  });
}

export function settings(): Draw {
  const tones = choices("tones", "tone", TONES, (v) => chat.changeSettings(toneSettings(v)));
  const lengths = choices("lengths", "len", LENGTHS, (max) => chat.changeSettings({ max }));
  const seedRow = $("dials").firstElementChild!;
  const dials = DIALS.map((d) => {
    const input = h("input", { id: d.id, type: "range", min: String(d.min), max: String(d.max), step: String(d.step) });
    const output = h("output", {}, "");
    output.setAttribute("for", d.id);
    input.oninput = () => chat.changeSettings({ [d.key]: input.value });
    $("dials").insertBefore(h("label", { className: "dial" }, h("span", {}, d.label), output, input, h("small", {}, d.about)), seedRow);
    return { ...d, input, output };
  });
  const seed = $<HTMLInputElement>("p-seed"), system = $<HTMLTextAreaElement>("p-system");
  const text = (el: HTMLInputElement | HTMLTextAreaElement, key: keyof Settings) => { el.oninput = () => chat.changeSettings({ [key]: el.value }); };
  text(seed, "seed");
  text(system, "system");
  $("settings").onsubmit = (e) => e.preventDefault();
  $("prefs-reset").onclick = chat.resetSettings;
  $("prefs-close").onclick = () => { chat.openSettings(false); $("settings-button").focus(); };
  const changed = memo();

  return (s) => {
    $("settings").hidden = !s.settingsOpen;
    changed([s.settings], () => {
      for (const input of tones) input.checked = input.value === tone(s.settings);
      for (const input of lengths) input.checked = input.value === s.settings.max;
      for (const d of dials) {
        d.input.value = s.settings[d.key];
        d.input.style.setProperty("--p", dialFill(s.settings[d.key], d.min, d.max));
        d.output.textContent = dialText(s.settings[d.key]);
      }
      if (seed.value !== s.settings.seed) seed.value = s.settings.seed;
      if (system.value !== s.settings.system) system.value = s.settings.system;
    });
  };
}
