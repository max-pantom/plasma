import { useEffect, useMemo, useState, type FormEvent } from "react";
import { Cell, type Tokenizer } from "@primitive8/cell";
import { Pulse, type SavedModel } from "@primitive8/pulse";
import { usePulseChat } from "@primitive8/pulse/react";

// ?model=owner/repo (Hugging Face) or ?model=URL loads another qwen2 GGUF. ?worker=1 runs the engine in a Web Worker.
const params = new URLSearchParams(location.search);

export function App() {
  const [draft, setDraft] = useState("");
  const chat = usePulseChat({
    model: params.get("model") ?? "qwen2.5-0.5b",
    worker: params.has("worker"),
    system: "You are a concise assistant.",
    maxTokens: 200,
  });
  const { status, messages, ai, error, percent, progress, stats, isBusy } = chat;
  const tokens = useTokenCount(draft);

  function submit(event: FormEvent) {
    event.preventDefault();
    if (isBusy || !draft.trim()) return;
    void chat.send(draft);
    setDraft("");
  }

  if (status === "unsupported") {
    return <main><h1>Pulse</h1><p id="status">This browser has no WebGPU, or the page is not on HTTPS or localhost.</p></main>;
  }

  return (
    <main>
      <h1>Pulse in a Vite app</h1>
      <p id="status" data-status={status}>
        {status === "idle" && "Not loaded."}
        {status === "loading" && `Loading: ${progress?.stage ?? "starting"} ${percent !== null ? `${percent}%` : ""}`}
        {ai && `Ready: ${ai.name}`}
        {error && ` Error: ${error.message}`}
      </p>
      {ai
        ? <button id="unload" type="button" onClick={chat.dispose}>Unload</button>
        : <button id="load" type="button" onClick={() => void chat.load()} disabled={status === "loading"}>Load the model</button>}
      <div id="transcript">{messages.map((m) => <p key={m.id} className={m.role}><b>{m.role}:</b> {m.content}</p>)}</div>
      <form onSubmit={submit}>
        <input id="prompt" value={draft} onChange={(e) => setDraft(e.target.value)} placeholder="Ask something" aria-label="Message" />
        <button id="send" disabled={isBusy}>Send</button>
        {isBusy && <button id="stop" type="button" onClick={chat.stop}>Stop</button>}
        {!isBusy && messages.length > 0 && <button id="retry" type="button" onClick={() => void chat.retry()}>Try again</button>}
        <small id="count">{tokens !== null && `${tokens} tokens`}</small>
      </form>
      <p id="stats">{stats && `${stats.newTokens} tokens, ${stats.decodeTokensPerSec.toFixed(1)} tok/s`}</p>
      <p><small>Saved models: <SavedModels key={status} /></small></p>
    </main>
  );
}

/** Cell on its own: a live token count of what is being typed. */
function useTokenCount(text: string): number | null {
  const [cell, setCell] = useState<Tokenizer | null>(null);
  useEffect(() => {
    let live = true, loaded: Tokenizer | null = null;
    Cell.load("qwen2.5").then((tok) => { if (live) setCell(loaded = tok); else tok.free(); }).catch(() => {});
    return () => { live = false; loaded?.free(); };
  }, []);
  return useMemo(() => (cell && text ? cell.count(text) : null), [cell, text]);
}

function SavedModels() {
  const [saved, setSaved] = useState<SavedModel[] | null>(null);
  useEffect(() => { Pulse.listSavedModels().then(setSaved); }, []);
  if (!saved) return "…";
  if (!saved.length) return "none";
  return saved.map((m) => <span key={m.url}>{m.id ?? m.url} ({(m.bytes / 1e6).toFixed(0)} MB{m.complete ? "" : ", partial"}) </span>);
}
