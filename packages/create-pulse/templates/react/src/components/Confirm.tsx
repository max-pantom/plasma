import { useEffect, useRef } from "react";
import type { State } from "../core/controller";

/** Asks before a very large download or before deleting one. */
export function Confirm({ s }: { s: State }) {
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const el = dialog.current!;
    if (!s.confirm || el.open) return;
    el.returnValue = "no";
    el.showModal();
  }, [s.confirm]);

  return (
    <dialog id="confirm" className="confirm" aria-labelledby="confirm-title" ref={dialog} onClose={() => s.confirm?.resolve(dialog.current!.returnValue === "yes")}>
      <h2 id="confirm-title">{s.confirm?.title}</h2>
      <form method="dialog" className="panel-body">
        <div>{s.confirm?.lines.map((line) => <p key={line}>{line}</p>)}</div>
        <div className="dialog-actions">
          <button className="btn" value="no">Not now</button>
          <button className="btn primary" value="yes">{s.confirm?.yes}</button>
        </div>
      </form>
    </dialog>
  );
}
