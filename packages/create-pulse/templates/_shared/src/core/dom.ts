// The small pieces of behaviour that need real elements, shared by every template.

/** The message box grows with its text, up to 160px. */
export function autosize(textarea: HTMLTextAreaElement) {
  textarea.style.height = "";
  if (textarea.value) textarea.style.height = Math.min(textarea.scrollHeight + 2, 160) + "px";
}

/** Enter sends and Shift+Enter makes a new line. On touch keyboards Return makes a new line and the Send button sends. */
export const sends = (e: KeyboardEvent) => e.key === "Enter" && !e.shiftKey && !e.isComposing && !matchMedia("(pointer: coarse)").matches;

/** Keeps a growing conversation scrolled to its end, unless the reader has scrolled up. */
export function follower(away: (isAway: boolean) => void) {
  let follow = true, turns = 0, top = 0;
  const end = (el: HTMLElement) => { el.scrollTop = el.scrollHeight; top = el.scrollTop; };
  return {
    scrolled(el: HTMLElement) {
      // A scroll event can arrive after more text has, so being far from the end isn't enough: only moving up stops following.
      if (el.scrollHeight - el.scrollTop - el.clientHeight < 40) follow = true;
      else if (el.scrollTop < top) follow = false;
      top = el.scrollTop;
      away(!follow);
    },
    /** Call after every redraw, with the number of turns. A new turn always scrolls to it. */
    changed(el: HTMLElement, count: number) {
      if (count > turns) follow = true;
      turns = count;
      if (follow) end(el);
      away(!follow);
    },
    jump(el: HTMLElement) {
      end(el);
      el.focus({ preventScroll: true });
    },
  };
}

/** The line in the status bar: one spike per recent token. */
export function tracePath(beats: number[]) {
  let d = `M0 13H${96 - beats.length * 6}`;
  for (const [i, v] of beats.entries()) {
    const x = 96 - (beats.length - i) * 6;
    d += `H${x + 2}L${x + 3} ${Math.round((13 - v * 12) * 10) / 10}L${x + 4} 15L${x + 5} 13H${x + 6}`;
  }
  return d;
}

let lastBeat = 0;
/** The block in the status bar beats while tokens arrive: at most three times a second. */
export function beatCore(core: Element, beats: number[]) {
  const now = performance.now();
  if (!beats.length || matchMedia("(prefers-reduced-motion: reduce)").matches || now - lastBeat <= 340) return;
  lastBeat = now;
  core.lastElementChild?.animate([{ opacity: 1, transform: "translateY(-2px)" }, { opacity: 0, transform: "none" }], { duration: 320, easing: "ease-out" });
}

export const canFullscreen = () => Boolean(document.fullscreenEnabled);
