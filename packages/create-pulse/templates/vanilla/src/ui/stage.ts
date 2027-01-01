// Which model, what it needs, and the button that loads it.
import { paintStack } from "../core/art";
import { chat } from "../core/controller";
import type { Button } from "../core/view";
import { $, h, icon, memo, type Draw } from "./h";

export function stage(): Draw {
  const main = $<HTMLButtonElement>("load-btn"), alt = $<HTMLButtonElement>("alt-btn");
  const buttons = memo(), lists = memo();
  const wire = (el: HTMLButtonElement, button: Button | null) => {
    el.hidden = !button;
    if (button) el.replaceChildren(...(button.icon ? [icon(button.icon)] : []), button.label);
    el.onclick = button && (() => chat.load({ save: button.run === "load" }));
  };
  $("more-btn").onclick = () => chat.openModels(true);
  $("cancel-btn").onclick = chat.cancelLoad;

  return (s, view) => {
    const load = s.loading;
    $("stage").hidden = !view.shown;
    paintStack($("stage-art"), s.selected, view.arrived);
    $("stage-title").textContent = view.title;
    $("stage-text").textContent = view.text;
    lists([JSON.stringify(view.facts), view.notes.join()], () => {
      $("stage-facts").replaceChildren(...view.facts.map(([label, value]) => h("div", {}, h("dt", {}, label), h("dd", {}, value))));
      $("stage-notes").replaceChildren(...view.notes.map((note) => h("li", {}, note)));
    });
    buttons([view.primary?.label, view.alt?.label], () => { wire(main, view.primary); wire(alt, view.alt); });
    $("more-btn").hidden = !view.more;
    $("cancel-btn").hidden = !load;
    $("meter").hidden = !load;
    $("progress-bar").setAttribute("aria-valuenow", String(load?.percent ?? 0));
    if (load) $("progress-bar").setAttribute("aria-valuetext", `${load.label}, ${load.percent}%`);
    $("progress-fill").style.transform = `scaleX(${(load?.percent ?? 0) / 100})`;
    $("load-stage").textContent = load?.label ?? "";
    $("load-numbers").textContent = load?.numbers ?? "";
  };
}
