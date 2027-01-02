import { useEffect, useRef } from "react";
import { coreMarks } from "../core/art";
import type { State } from "../core/controller";
import { beatCore, tracePath } from "../core/dom";

const core = { __html: coreMarks() };

/** Numbers measured in this tab. */
export function StatusBar({ s }: { s: State }) {
  const mark = useRef<HTMLSpanElement>(null);
  useEffect(() => beatCore(mark.current!, s.beats), [s.beats]);
  return (
    <div className="statusbar" aria-label="Measured in this tab">
      <span><b id="s-tps">{s.stats.tps}</b> tokens/s</span>
      <span><b id="s-ttft">{s.stats.ttft}</b> first token</span>
      <span className="opt"><b id="s-load">{s.stats.load}</b> load</span>
      <span className="opt"><b id="s-size">{s.stats.size}</b> weights</span>
      <span className="opt" id="load-detail">{s.stats.detail}</span>
      <span id="core" aria-hidden="true" hidden={!s.engine} ref={mark} dangerouslySetInnerHTML={core} />
      <svg id="trace" viewBox="0 0 96 16" preserveAspectRatio="none" aria-hidden="true"><path d={tracePath(s.beats)} /></svg>
    </div>
  );
}
