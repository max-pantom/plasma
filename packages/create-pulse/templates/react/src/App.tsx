import { useEffect, useRef } from "react";
import { Alerts } from "./components/Alerts";
import { Composer } from "./components/Composer";
import { Confirm } from "./components/Confirm";
import { Models } from "./components/Models";
import { Settings } from "./components/Settings";
import { Stage } from "./components/Stage";
import { StatusBar } from "./components/StatusBar";
import { Toolbar } from "./components/Toolbar";
import { Transcript } from "./components/Transcript";
import { chat } from "./core/controller";
import { mountRays } from "./core/rays";
import { stageView } from "./core/view";
import { useChat } from "./useChat";

export function App() {
  const s = useChat();
  const view = stageView(s);
  const rays = useRef<HTMLDivElement>(null);
  useEffect(() => { void chat.start(); }, []);
  useEffect(() => mountRays(rays.current!), []);

  return (
    <>
      <div className="rays" ref={rays} />
      <main>
        <section className={view.picking ? "app picking" : "app"} id="app" aria-label="Chat with a model on your device">
          <Models s={s} />
          <div className="chat">
            <Toolbar s={s} />
            <Alerts s={s} />
            <div className="view">
              <Stage s={s} view={view} />
              <Transcript s={s} hidden={view.shown} />
            </div>
            <Composer s={s} />
          </div>
          <Settings s={s} />
          <StatusBar s={s} />
        </section>
      </main>
      <Confirm s={s} />
      <p id="sr" className="sr-only" role="status" aria-live="polite" />
    </>
  );
}
