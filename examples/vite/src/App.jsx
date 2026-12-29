import { useEffect, useMemo, useRef, useState } from "react";
import { Pulse } from "@primitive8/pulse";
import { usePulse } from "@primitive8/pulse/react";
import { Cell } from "@primitive8/cell";

// ?model=URL loads another qwen2 Q4_0 GGUF (this page assumes it has no separate output layer, like Qwen2.5 0.5B and 1.5B).
// ?worker=1 runs the engine in a Web Worker.
const params = new URLSearchParams(location.search);
const customUrl = params.get("model");

export function App() {
  const { status, progress, error, ai, load, dispose } = usePulse(
    customUrl ?? "qwen2.5-0.5b",
    { worker: params.has("worker"), ...(customUrl ? { tiedOutput: true } : {}) },
  );
  const [turns, setTurns] = useState([]);
  const [draft, setDraft] = useState("");
  const [running, setRunning] = useState(false);
  const [stats, setStats] = useState("");
  const [counter, setCounter] = useState(null);
  const chat = useRef(null);
  const stream = useRef(null);

  // Cell, for a live token count of what is being typed.
  useEffect(() => {
    let live = true, loaded = null;
    Cell.load("qwen2.5").then((tok) => { if (live) { loaded = tok; setCounter(tok); } else tok.free(); }).catch(() => {});
    return () => { live = false; loaded?.free(); };
  }, []);
  const tokens = useMemo(() => (counter && draft ? counter.count(draft) : null), [counter, draft]);

  useEffect(() => { chat.current = ai ? ai.chat({ system: "You are a concise assistant." }) : null; setTurns([]); }, [ai]);

  async function send(event) {
    event.preventDefault();
    const text = draft.trim();
    if (!text || running || !chat.current) return;
    setDraft("");
    setRunning(true);
    setTurns((t) => [...t, { role: "user", text }, { role: "assistant", text: "" }]);
    try {
      stream.current = chat.current.send(text, { maxTokens: 200 });
      for await (const piece of stream.current) {
        setTurns((t) => { const copy = t.slice(); copy[copy.length - 1] = { role: "assistant", text: copy[copy.length - 1].text + piece }; return copy; });
      }
      const { stats } = await stream.current.result;
      setStats(`${stats.newTokens} tokens, ${stats.decodeTokensPerSec.toFixed(1)} tok/s`);
    } catch (e) {
      setStats(`Failed: ${e.message}`);
    } finally {
      setRunning(false);
    }
  }

  if (status === "unsupported") {
    return <main><h1>Pulse</h1><p id="status">This browser has no WebGPU, or the page is not on HTTPS or localhost.</p></main>;
  }

  return (
    <main>
      <h1>Pulse in a Vite app</h1>
      <p id="status" data-status={status}>
        {status === "idle" && "Not loaded."}
        {status === "loading" && `Loading: ${progress?.stage ?? "starting"}${progress?.fraction != null ? ` ${(progress.fraction * 100).toFixed(0)}%` : ""}`}
        {status === "ready" && `Ready: ${ai.name}`}
        {status === "error" && `Error: ${error.message}`}
      </p>
      {status !== "ready" && <button id="load" onClick={load} disabled={status === "loading"}>Load the model</button>}
      {status === "ready" && <button id="unload" onClick={dispose}>Unload</button>}
      <div id="transcript">{turns.map((t, i) => <p key={i} className={t.role}><b>{t.role}:</b> {t.text}</p>)}</div>
      <form onSubmit={send}>
        <input id="prompt" value={draft} onChange={(e) => setDraft(e.target.value)} placeholder="Ask something" disabled={status !== "ready"} />
        <button id="send" disabled={status !== "ready" || running}>Send</button>
        {running && <button id="stop" type="button" onClick={() => stream.current?.abort()}>Stop</button>}
        <small id="count">{tokens != null ? `${tokens} tokens` : ""}</small>
      </form>
      <p id="stats">{stats}</p>
      <p><small>Saved models: <SavedModels key={status} /></small></p>
    </main>
  );
}

function SavedModels() {
  const [saved, setSaved] = useState(null);
  useEffect(() => { Pulse.listSavedModels().then(setSaved); }, []);
  if (!saved) return "…";
  if (!saved.length) return "none";
  return saved.map((m) => (
    <span key={m.url}>
      {m.id ?? m.url} ({(m.bytes / 1e6).toFixed(0)} MB{m.complete ? "" : ", partial"}){" "}
      <button onClick={() => Pulse.deleteSavedModel(m.id ?? m.url).then(() => Pulse.listSavedModels().then(setSaved))}>delete</button>
    </span>
  ));
}
