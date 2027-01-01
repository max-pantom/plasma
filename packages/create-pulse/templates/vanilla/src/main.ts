// The page is in index.html. Each file in ui/ fills one part of it and redraws that part when the state changes.
import { chat, type State } from "./core/controller";
import { ICONS, type IconName } from "./core/icons";
import { mountRays } from "./core/rays";
import { stageView } from "./core/view";
import { composer } from "./ui/composer";
import { confirmBox } from "./ui/confirm";
import { $ } from "./ui/h";
import { models } from "./ui/models";
import { settings } from "./ui/settings";
import { stage } from "./ui/stage";
import { statusBar } from "./ui/statusBar";
import { toolbar } from "./ui/toolbar";
import { transcript } from "./ui/transcript";
import "./styles/chat.css";

for (const el of document.querySelectorAll<HTMLElement>("[data-icon]")) el.innerHTML = ICONS[el.dataset.icon as IconName];

const parts = [toolbar(), transcript(), composer(), settings(), models(), statusBar(), confirmBox()];
const drawStage = stage();

chat.subscribe((s: State) => {
  const view = stageView(s);
  $("app").classList.toggle("picking", view.picking);
  drawStage(s, view);
  for (const draw of parts) draw(s, view);
});
mountRays(document.querySelector<HTMLElement>(".rays")!);
void chat.start();
