import { memo, useLayoutEffect, useRef } from "react";
import { chat, type Turn as TurnData } from "../core/controller";
import { renderMarkdown } from "../core/markdown";
import { Icon } from "./Icon";

export const Turn = memo(function Turn({ turn, last, ready }: { turn: TurnData; last: boolean; ready: boolean }) {
  const body = useRef<HTMLDivElement>(null);
  // Answers are Markdown. It is drawn by hand so that only the blocks that changed are replaced while streaming.
  useLayoutEffect(() => {
    const el = body.current!;
    if (turn.role === "user") el.textContent = turn.content;
    else if (!turn.content && !turn.streaming) el.textContent = "(no answer)";
    else renderMarkdown(el, turn.content, { copy: chat.copy });
  }, [turn]);

  return (
    <article className={`turn ${turn.role}`}>
      <h3>{turn.who}</h3>
      <div className={turn.streaming ? "body streaming" : "body"} ref={body} />
      {turn.role === "assistant" && !turn.streaming && (
        <div className="turn-foot">
          {turn.content && <button type="button" className="btn sm" onClick={(e) => chat.copy(turn.content, e.currentTarget)}><Icon name="copy" /><span className="label">Copy</span></button>}
          {last && <button type="button" className="btn sm" disabled={!ready} onClick={chat.retry}><Icon name="refresh" /><span className="label">Retry</span></button>}
          {turn.note && <span className="turn-note">{turn.note}</span>}
        </div>
      )}
    </article>
  );
});
