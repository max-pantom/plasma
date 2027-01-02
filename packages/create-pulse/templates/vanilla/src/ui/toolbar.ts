// The top bar and the two alerts under it.
import { APP_NAME, LOGO } from "../config";
import { chat } from "../core/controller";
import { canFullscreen } from "../core/dom";
import { reloadLabel } from "../core/view";
import { $, type Draw } from "./h";

export function toolbar(): Draw {
  const logo = document.querySelector<HTMLImageElement>(".home")!;
  const name = document.querySelector<HTMLElement>(".app-name")!;
  if (LOGO) Object.assign(logo, { src: LOGO, alt: APP_NAME, hidden: false });
  else Object.assign(name, { textContent: APP_NAME, hidden: false });
  $("clear").onclick = chat.newChat;
  $("widen").onclick = $("narrow").onclick = chat.toggleFullscreen;
  $("reload-btn").onclick = () => chat.load();
  $("error-close").onclick = chat.dismissError;

  return (s) => {
    $("run-note").textContent = s.activity;
    $<HTMLButtonElement>("clear").disabled = !s.messages.length || s.generating;
    $("widen").hidden = s.fullscreen || !canFullscreen();
    $("narrow").hidden = !s.fullscreen;
    $("device-lost").hidden = !s.deviceLost;
    $("reload-btn").lastElementChild!.textContent = reloadLabel(s);
    $("error-box").hidden = !s.error;
    if ($("error").textContent !== s.error) $("error").textContent = s.error;
  };
}
