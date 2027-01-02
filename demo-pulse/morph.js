// Text that changes in place, letter by letter (torph, npm). It keeps still when the visitor asks for less motion.
import { TextMorph } from "./torph.js";
const kept = new WeakMap();
export function swap(element, text) {
  let m = kept.get(element);
  if (!m) { kept.set(element, m = { morph: new TextMorph({ element, duration: 320 }), text: element.textContent }); m.morph.update(m.text); }
  if (m.text !== text) m.morph.update(m.text = text);
}
