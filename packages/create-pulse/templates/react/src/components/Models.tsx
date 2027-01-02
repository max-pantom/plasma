import { useEffect, useRef } from "react";
import { chat, type State } from "../core/controller";
import { modelRows, storageLine } from "../core/view";
import { Icon } from "./Icon";

export function Models({ s }: { s: State }) {
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const el = dialog.current!;
    if (s.modelsOpen && !el.open) el.showModal();
    else if (!s.modelsOpen && el.open) el.close();
  }, [s.modelsOpen]);

  return (
    <dialog className="shelf" id="shelf" aria-labelledby="shelf-title" ref={dialog} onClose={() => chat.openModels(false)}
      onClick={(e) => { if (e.target === dialog.current) chat.openModels(false); }}>
      <div className="pane-head">
        <h2 id="shelf-title">Models</h2>
        <button id="shelf-close" className="tag" type="button" onClick={() => chat.openModels(false)}>Close</button>
      </div>
      <ul id="model-list" aria-labelledby="shelf-title">
        {modelRows(s).map((row) => (
          <li key={row.model.id}>
            <button type="button" className="model" aria-pressed={row.selected} disabled={row.disabled} onClick={() => chat.selectModel(row.model)}>
              <span className="model-text">
                <span className="model-name">{row.model.name}</span>
                <span className="model-use">{row.model.about}</span>
                <span className="model-meta">{row.download}</span>
                {row.tag && <span className="chip">{row.tag}</span>}
              </span>
            </button>
            {row.deleteLabel && (
              <button type="button" className="btn sm delete" disabled={Boolean(s.loading)} aria-label={`${row.deleteLabel}: ${row.model.name}`} onClick={() => chat.deleteModel(row.model)}>
                <Icon name="trash" />{row.deleteLabel}
              </button>
            )}
          </li>
        ))}
      </ul>
      <p className="storage-line" id="storage-line">{storageLine(s)}</p>
    </dialog>
  );
}
