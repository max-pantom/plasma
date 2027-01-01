import { useEffect, useRef, useState } from "react";
import { EXAMPLES } from "../config";
import { paintStack } from "../core/art";
import { canSend, chat, type State } from "../core/controller";
import { follower } from "../core/dom";
import { Icon } from "./Icon";
import { Turn } from "./Turn";

/** What the window shows once a model is loaded and nothing has been said. */
function Empty({ s }: { s: State }) {
  const art = useRef<HTMLDivElement>(null);
  useEffect(() => { if (s.engine) paintStack(art.current!, s.engine, 1, true); }, [s.engine]);
  return (
    <div className="empty">
      <div className="empty-art" aria-hidden="true" ref={art} />
      <h2>The model is loaded.</h2>
      <p>It runs on this device. Small models make mistakes, so check anything that matters.</p>
      <div className="examples">
        {EXAMPLES.map((text) => <button key={text} type="button" className="btn" onClick={() => chat.useExample(text)}>{text}</button>)}
      </div>
    </div>
  );
}

export function Transcript({ s, hidden }: { s: State; hidden: boolean }) {
  const log = useRef<HTMLDivElement>(null);
  const [away, setAway] = useState(false);
  const [follow] = useState(() => follower(setAway));
  useEffect(() => { if (!hidden) follow.changed(log.current!, s.messages.length); }, [follow, hidden, s.messages, s.fullAfter]);

  return (
    <>
      <div id="transcript" className="transcript" tabIndex={0} role="log" aria-live="off" aria-label="Conversation" hidden={hidden}
        ref={log} onScroll={() => follow.scrolled(log.current!)}>
        {!s.messages.length && s.engine && <Empty s={s} />}
        {s.messages.map((turn, i) => [
          <Turn key={turn.id} turn={turn} last={i === s.messages.length - 1} ready={canSend(s)} />,
          s.fullAfter === turn.id && (
            <div key="full" className="context-note">
              <p>This chat filled the model's memory, so its oldest messages are no longer sent to it.</p>
              <button type="button" className="btn sm" onClick={chat.newChat}><Icon name="edit" /><span className="label">Start a new chat</span></button>
            </div>
          ),
        ])}
      </div>
      <button id="jump" className="tag jump" type="button" hidden={hidden || !away} onClick={() => follow.jump(log.current!)}>Latest ↓</button>
    </>
  );
}
