import { useEffect, useRef } from "react";
import { canSend, chat, type State } from "../core/controller";
import { autosize, sends } from "../core/dom";
import { placeholder, settingsSummary } from "../core/view";

export function Composer({ s }: { s: State }) {
  const prompt = useRef<HTMLTextAreaElement>(null);
  useEffect(() => autosize(prompt.current!), [s.draft]);

  return (
    <form id="composer" className="composer" onSubmit={(e) => { e.preventDefault(); chat.send(); }}>
      <label htmlFor="prompt" className="sr-only">Message</label>
      <textarea id="prompt" ref={prompt} rows={1} placeholder={placeholder(s)} enterKeyHint="send" value={s.draft}
        onChange={(e) => chat.setDraft(e.target.value)}
        onKeyDown={(e) => { if (sends(e.nativeEvent)) { e.preventDefault(); chat.send(); } }} />
      <div className="tools">
        <button id="model-button" className="tag" type="button" aria-haspopup="dialog" onClick={() => chat.openModels(true)}>
          <span id="model-button-name">{s.selected.name}</span>
        </button>
        <button id="settings-button" className="tag" type="button" aria-controls="settings" aria-expanded={s.settingsOpen} onClick={() => chat.openSettings(!s.settingsOpen)}>
          Settings<span id="prefs-now">{settingsSummary(s.settings)}</span>
        </button>
        <span className="grow" />
        <button id="stop" className="btn primary" type="button" hidden={!s.generating} disabled={!s.generating} onClick={chat.stop}>Stop</button>
        <button id="send" className="btn primary" type="submit" hidden={s.generating} disabled={!canSend(s)}>Send</button>
      </div>
    </form>
  );
}
