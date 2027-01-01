import { chat, type State } from "../core/controller";
import { reloadLabel } from "../core/view";
import { Icon } from "./Icon";

export function Alerts({ s }: { s: State }) {
  return (
    <div className="alerts">
      <div id="device-lost" className="alert" role="alert" hidden={!s.deviceLost}>
        <Icon name="warning" />
        <p><b>The GPU reset.</b> Browsers do this when graphics memory runs short or a driver restarts. Your chat is still here.</p>
        <button id="reload-btn" className="btn sm" type="button" onClick={() => chat.load()}><Icon name="refresh" />{reloadLabel(s)}</button>
      </div>
      <div id="error-box" className="alert" hidden={!s.error}>
        <Icon name="warning" />
        <p id="error" role="alert">{s.error}</p>
        <button id="error-close" className="btn sm icon" type="button" aria-label="Dismiss" onClick={chat.dismissError}><Icon name="close" /></button>
      </div>
    </div>
  );
}
