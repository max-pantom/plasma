import { APP_NAME, LOGO } from "../config";
import { chat, type State } from "../core/controller";
import { canFullscreen } from "../core/dom";

export function Toolbar({ s }: { s: State }) {
  return (
    <div className="toolbar">
      {LOGO ? <img className="home" src={LOGO} alt={APP_NAME} width={66} height={24} /> : <span className="app-name">{APP_NAME}</span>}
      <span id="run-note" className="run-note">{s.activity}</span>
      <span className="grow" />
      <button id="clear" className="tag" type="button" disabled={!s.messages.length || s.generating} onClick={chat.newChat}>New chat</button>
      <button id="widen" className="tag" type="button" hidden={s.fullscreen || !canFullscreen()} onClick={chat.toggleFullscreen}>Full screen</button>
      <button id="narrow" className="tag" type="button" hidden={!s.fullscreen} onClick={chat.toggleFullscreen}>Close</button>
    </div>
  );
}
