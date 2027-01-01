// The page react.browser.mjs drives: two chats on one model, and a plain usePulse, in Strict Mode.
import { StrictMode, useState } from "react";
import { createRoot } from "react-dom/client";
import { renderToString } from "react-dom/server";
import { usePulse, usePulseChat } from "@primitive8/pulse/react";

const w = window as unknown as Record<string, any>;
const model = new URL("/model.gguf", location.href).href;
w.finished = [];
w.renders = 0;

function Chat({ id }: { id: string }) {
  const chat = usePulseChat({ model, system: "You are a concise assistant.", maxTokens: 60, onFinish: (m) => w.finished.push([id, m.content]) });
  w[id] = chat;
  w.renders++;
  return <p>{chat.status}</p>;
}
function Plain() { w.plain = usePulse(model); return null; }
function App() {
  const [show, setShow] = useState({ a: true, b: true, plain: true });
  w.show = setShow;
  return <>{show.a && <Chat id="a" />}{show.b && <Chat id="b" />}{show.plain && <Plain />}</>;
}
w.ssr = renderToString(<Chat id="server" />);
createRoot(document.getElementById("root")!).render(<StrictMode><App /></StrictMode>);
