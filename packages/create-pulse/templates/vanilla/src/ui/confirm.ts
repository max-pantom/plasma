// Asks before a very large download or before deleting one.
import { chat, type Confirm } from "../core/controller";
import { $, h, type Draw } from "./h";

export function confirmBox(): Draw {
  const dialog = $<HTMLDialogElement>("confirm");
  dialog.onclose = () => chat.getState().confirm?.resolve(dialog.returnValue === "yes");
  let shown: Confirm | null = null;
  return (s) => {
    if (s.confirm === shown) return;
    shown = s.confirm;
    if (!shown) return;
    $("confirm-title").textContent = shown.title;
    $("confirm-text").replaceChildren(...shown.lines.map((line) => h("p", {}, line)));
    $("confirm-yes").textContent = shown.yes;
    dialog.returnValue = "no";
    if (!dialog.open) dialog.showModal();
  };
}
