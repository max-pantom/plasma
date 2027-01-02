import type { CSSProperties } from "react";
import { chat, type State } from "../core/controller";
import { DIALS, LENGTHS, TONES, dialFill, dialText, tone, toneSettings } from "../core/view";

export function Settings({ s }: { s: State }) {
  const { settings } = s;
  const close = () => { chat.openSettings(false); document.getElementById("settings-button")?.focus(); };
  const choices = (name: string, options: typeof TONES, current: string, pick: (value: string) => void) => (
    <div className="choices">
      {options.map((o) => (
        <label key={o.value}>
          <input type="radio" name={name} value={o.value} checked={current === o.value} onChange={() => pick(o.value)} />
          <b>{o.name}</b><small>{o.about}</small>
        </label>
      ))}
    </div>
  );

  return (
    <form id="settings" className="prefs" aria-labelledby="prefs-title" hidden={!s.settingsOpen} onSubmit={(e) => e.preventDefault()}>
      <div className="pane-head">
        <h2 id="prefs-title">Settings</h2>
        <button id="prefs-reset" className="tag" type="button" onClick={chat.resetSettings}>Reset</button>
        <button id="prefs-close" className="tag" type="button" onClick={close}>Close</button>
      </div>
      <div className="prefs-body">
        <fieldset><legend>How it writes</legend>{choices("tone", TONES, tone(settings), (v) => chat.changeSettings(toneSettings(v)))}</fieldset>
        <fieldset><legend>Longest reply</legend>{choices("len", LENGTHS, settings.max, (max) => chat.changeSettings({ max }))}</fieldset>
        <label className="say">
          <span>Instructions</span>
          <textarea id="p-system" rows={3} placeholder="For example: Answer in one short paragraph." value={settings.system} onChange={(e) => chat.changeSettings({ system: e.target.value })} />
          <small>The model reads this before every message.</small>
        </label>
        <details className="tune">
          <summary>Exact numbers</summary>
          <div>
            {DIALS.map((d) => (
              <label className="dial" key={d.id}>
                <span>{d.label}</span>
                <output htmlFor={d.id}>{dialText(settings[d.key])}</output>
                <input id={d.id} type="range" min={d.min} max={d.max} step={d.step} value={settings[d.key]}
                  style={{ "--p": dialFill(settings[d.key], d.min, d.max) } as CSSProperties}
                  onChange={(e) => chat.changeSettings({ [d.key]: e.target.value })} />
                <small>{d.about}</small>
              </label>
            ))}
            <label className="dial">
              <span>Seed</span>
              <input id="p-seed" type="number" inputMode="numeric" min={0} step={1} placeholder="Random" value={settings.seed} onChange={(e) => chat.changeSettings({ seed: e.target.value })} />
              <small>The same number gives the same answer again.</small>
            </label>
          </div>
        </details>
      </div>
    </form>
  );
}
