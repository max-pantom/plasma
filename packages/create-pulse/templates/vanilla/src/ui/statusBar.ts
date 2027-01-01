// Numbers measured in this tab.
import { coreMarks } from "../core/art";
import { beatCore, tracePath } from "../core/dom";
import { $, memo, type Draw } from "./h";

export function statusBar(): Draw {
  $("core").innerHTML = coreMarks();
  const beats = memo();
  return (s) => {
    $("s-tps").textContent = s.stats.tps;
    $("s-ttft").textContent = s.stats.ttft;
    $("s-load").textContent = s.stats.load;
    $("s-size").textContent = s.stats.size;
    $("load-detail").textContent = s.stats.detail;
    $("core").hidden = !s.engine;
    beats([s.beats], () => {
      $("trace").firstElementChild!.setAttribute("d", tracePath(s.beats));
      beatCore($("core"), s.beats);
    });
  };
}
