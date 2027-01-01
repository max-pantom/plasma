import { useEffect, useRef } from "react";
import { paintStack } from "../core/art";
import { chat, type State } from "../core/controller";
import type { Button, stageView } from "../core/view";
import { Icon } from "./Icon";

const run = (button: Button) => chat.load({ save: button.run === "load" });

/** Which model, what it needs, and the button that loads it. */
export function Stage({ s, view }: { s: State; view: ReturnType<typeof stageView> }) {
  const art = useRef<HTMLDivElement>(null);
  useEffect(() => paintStack(art.current!, s.selected, view.arrived));
  const load = s.loading;

  return (
    <div id="stage" className="stage" hidden={!view.shown}>
      <div className="stage-inner">
        <div id="stage-art" className="stage-art" aria-hidden="true" ref={art} />
        <div className="stage-say">
          <h2 id="stage-title">{view.title}</h2>
          <p id="stage-text" className="stage-text">{view.text}</p>
          <dl id="stage-facts" className="facts">
            {view.facts.map(([label, value]) => <div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}
          </dl>
          <div id="meter" className="meter" hidden={!load}>
            <div id="progress-bar" className="track" role="progressbar" aria-label="Model load progress" aria-valuemin={0} aria-valuemax={100}
              aria-valuenow={load?.percent ?? 0} aria-valuetext={load ? `${load.label}, ${load.percent}%` : undefined}>
              <div id="progress-fill" style={{ transform: `scaleX(${(load?.percent ?? 0) / 100})` }} />
            </div>
            <p className="meter-line"><span id="load-stage">{load?.label}</span><span id="load-numbers">{load?.numbers}</span></p>
          </div>
          <div className="stage-actions">
            <button id="load-btn" className="btn primary" type="button" hidden={!view.primary} onClick={() => view.primary && run(view.primary)}>
              {view.primary?.icon && <Icon name={view.primary.icon} />}{view.primary?.label}
            </button>
            <button id="alt-btn" className="btn" type="button" hidden={!view.alt} onClick={() => view.alt && run(view.alt)}>{view.alt?.label}</button>
            <button id="more-btn" className="btn" type="button" aria-haspopup="dialog" hidden={!view.more} onClick={() => chat.openModels(true)}>Other models</button>
            <button id="cancel-btn" className="btn" type="button" hidden={!load} onClick={chat.cancelLoad}>Cancel</button>
          </div>
          <ul id="stage-notes" className="stage-notes">{view.notes.map((note) => <li key={note}>{note}</li>)}</ul>
        </div>
      </div>
    </div>
  );
}
