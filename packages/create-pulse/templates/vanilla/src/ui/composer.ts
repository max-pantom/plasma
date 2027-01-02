import { canSend, chat } from "../core/controller";
import { autosize, sends } from "../core/dom";
import { placeholder, settingsSummary } from "../core/view";
import { $, memo, type Draw } from "./h";

export function composer(): Draw {
  const prompt = $<HTMLTextAreaElement>("prompt");
  const draft = memo();
  $("composer").onsubmit = (e) => { e.preventDefault(); chat.send(); };
  prompt.oninput = () => chat.setDraft(prompt.value);
  prompt.onkeydown = (e) => { if (sends(e)) { e.preventDefault(); chat.send(); } };
  $("model-button").onclick = () => chat.openModels(true);
  $("settings-button").onclick = () => chat.openSettings(!chat.getState().settingsOpen);
  $("stop").onclick = chat.stop;

  return (s) => {
    draft([s.draft], () => {
      if (prompt.value !== s.draft) prompt.value = s.draft;
      autosize(prompt);
    });
    prompt.placeholder = placeholder(s);
    $("model-button-name").textContent = s.selected.name;
    $("settings-button").setAttribute("aria-expanded", String(s.settingsOpen));
    $("prefs-now").textContent = settingsSummary(s.settings);
    $("stop").hidden = !s.generating;
    $<HTMLButtonElement>("stop").disabled = !s.generating;
    $("send").hidden = s.generating;
    $<HTMLButtonElement>("send").disabled = !canSend(s);
  };
}
