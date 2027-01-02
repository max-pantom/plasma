// The conversation. A turn's element is kept and updated, so that streaming only replaces what changed.
import { EXAMPLES, type ModelOption } from "../config";
import { paintStack } from "../core/art";
import { canSend, chat, type Turn } from "../core/controller";
import { follower } from "../core/dom";
import { renderMarkdown } from "../core/markdown";
import { $, h, icon, memo, type Draw } from "./h";

function action(name: "copy" | "refresh" | "edit", label: string, run: (button: HTMLButtonElement) => void) {
  const button = h("button", { type: "button", className: "btn sm" }, icon(name), h("span", { className: "label" }, label));
  button.onclick = () => run(button);
  return button;
}

/** What the window shows once a model is loaded and nothing has been said. */
function empty(model: ModelOption) {
  const art = h("div", { className: "empty-art", ariaHidden: "true" });
  paintStack(art, model, 1, true);
  const examples = EXAMPLES.map((text) => h("button", { type: "button", className: "btn", onclick: () => chat.useExample(text) }, text));
  return h("div", { className: "empty" }, art,
    h("h2", {}, "The model is loaded."),
    h("p", {}, "It runs on this device. Small models make mistakes, so check anything that matters."),
    h("div", { className: "examples" }, ...examples));
}

function turnView() {
  const body = h("div", { className: "body" }), who = h("h3");
  const el = h("article", {}, who, body);
  const changed = memo();
  return {
    el,
    draw(turn: Turn, last: boolean, ready: boolean) {
      changed([turn, last, ready], () => {
        el.className = `turn ${turn.role}`;
        who.textContent = turn.who;
        body.classList.toggle("streaming", Boolean(turn.streaming));
        if (turn.role === "user") body.textContent = turn.content;
        else if (!turn.content && !turn.streaming) body.textContent = "(no answer)";
        else renderMarkdown(body, turn.content, { copy: chat.copy });
        el.querySelector(":scope > .turn-foot")?.remove();
        if (turn.role !== "assistant" || turn.streaming) return;
        const foot = h("div", { className: "turn-foot" });
        if (turn.content) foot.append(action("copy", "Copy", (b) => void chat.copy(turn.content, b)));
        if (last) foot.append(Object.assign(action("refresh", "Retry", () => chat.retry()), { disabled: !ready }));
        if (turn.note) foot.append(h("span", { className: "turn-note" }, turn.note));
        el.append(foot);
      });
    },
  };
}

export function transcript(): Draw {
  const log = $("transcript"), jump = $("jump");
  const follow = follower((away) => { jump.hidden = !away || log.hidden; });
  const turns = new Map<number, ReturnType<typeof turnView>>();
  const note = h("div", { className: "context-note" },
    h("p", {}, "This chat filled the model's memory, so its oldest messages are no longer sent to it."),
    action("edit", "Start a new chat", () => chat.newChat()));
  const changed = memo();
  let blank: { model: ModelOption; el: HTMLElement } | null = null;
  log.addEventListener("scroll", () => follow.scrolled(log), { passive: true });
  jump.onclick = () => follow.jump(log);

  return (s, view) => {
    changed([view.shown, s.messages, s.fullAfter, s.engine, canSend(s)], () => {
      log.hidden = view.shown;
      const children: Element[] = [];
      if (!s.messages.length && s.engine) {
        if (blank?.model !== s.engine) blank = { model: s.engine, el: empty(s.engine) };
        children.push(blank.el);
      }
      s.messages.forEach((turn, i) => {
        let row = turns.get(turn.id);
        if (!row) turns.set(turn.id, (row = turnView()));
        row.draw(turn, i === s.messages.length - 1, canSend(s));
        children.push(row.el);
        if (s.fullAfter === turn.id) children.push(note);
      });
      // Only touch what moved, so focus and text selection survive a redraw.
      children.forEach((child, i) => { if (log.children[i] !== child) log.insertBefore(child, log.children[i] ?? null); });
      while (log.children.length > children.length) log.lastElementChild!.remove();
      for (const id of turns.keys()) if (!s.messages.some((m) => m.id === id)) turns.delete(id);
      if (view.shown) jump.hidden = true;
      else follow.changed(log, s.messages.length);
    });
  };
}
