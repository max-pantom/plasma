import { chat } from "../core/controller";
import { modelRows, storageLine } from "../core/view";
import { $, h, icon, memo, type Draw } from "./h";

export function models(): Draw {
  const dialog = $<HTMLDialogElement>("shelf"), list = $("model-list");
  const changed = memo();
  $("shelf-close").onclick = () => chat.openModels(false);
  dialog.onclose = () => chat.openModels(false);
  dialog.onclick = (e) => { if (e.target === dialog) chat.openModels(false); };

  return (s) => {
    changed([s.selected, s.saved, s.engine, s.loading?.model], () => {
      const focused = document.activeElement?.closest("#model-list") ? (document.activeElement as HTMLElement).dataset.key : null;
      list.replaceChildren(...modelRows(s).map((row) => {
        const pick = h("button", { type: "button", className: "model", disabled: row.disabled, onclick: () => chat.selectModel(row.model) },
          h("span", { className: "model-text" },
            h("span", { className: "model-name" }, row.model.name),
            h("span", { className: "model-use" }, row.model.about),
            h("span", { className: "model-meta" }, row.download),
            ...(row.tag ? [h("span", { className: "chip" }, row.tag)] : [])));
        pick.setAttribute("aria-pressed", String(row.selected));
        pick.dataset.key = row.model.id;
        const li = h("li", {}, pick);
        if (row.deleteLabel) {
          const del = h("button", { type: "button", className: "btn sm delete", disabled: Boolean(s.loading), onclick: () => void chat.deleteModel(row.model) }, icon("trash"), row.deleteLabel);
          del.setAttribute("aria-label", `${row.deleteLabel}: ${row.model.name}`);
          del.dataset.key = `${row.model.id}-delete`;
          li.append(del);
        }
        return li;
      }));
      if (focused) list.querySelector<HTMLElement>(`[data-key="${focused}"]`)?.focus();
      $("storage-line").textContent = storageLine(s);
    });
    if (s.modelsOpen && !dialog.open) dialog.showModal();
    else if (!s.modelsOpen && dialog.open) dialog.close();
  };
}
