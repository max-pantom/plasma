import type { State } from "../core/controller";
import { ICONS, type IconName } from "../core/icons";
import type { stageView } from "../core/view";

/** What main.ts calls after every change. */
export type Draw = (state: State, view: ReturnType<typeof stageView>) => void;

export const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;

/** An element with properties and children. Text children become text nodes, never HTML. */
export function h<K extends keyof HTMLElementTagNameMap>(tag: K, props: Partial<HTMLElementTagNameMap[K]> = {}, ...children: (Node | string)[]): HTMLElementTagNameMap[K] {
  const el = document.createElement(tag);
  Object.assign(el, props);
  el.append(...children);
  return el;
}

export function icon(name: IconName) {
  const span = h("span", { className: "ico" });
  span.innerHTML = ICONS[name];
  return span;
}

/** Runs `draw` only when one of the values it depends on has changed. */
export function memo() {
  let before: unknown[] | undefined;
  return (values: unknown[], draw: () => void) => {
    if (before && values.every((value, i) => value === before![i])) return;
    before = values;
    draw();
  };
}
