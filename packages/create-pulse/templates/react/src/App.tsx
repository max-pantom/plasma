import { useState, type FormEvent } from "react";
import { usePulseChat } from "@primitive8/pulse/react";

// Put any Qwen2-type GGUF model from Hugging Face here, as "hf:owner/repo".
const MODEL = "qwen2.5-0.5b";

export function App() {
  const [draft, setDraft] = useState("");
  const { messages, status, percent, error, isBusy, send, stop, retry, clear } = usePulseChat({
    model: MODEL,
    system: "You are a helpful assistant.",
    worker: true,
  });

  function submit(event: FormEvent) {
    event.preventDefault();
    if (isBusy || !draft.trim()) return;
    void send(draft); // the first message also loads the model
    setDraft("");
  }

  if (status === "unsupported") return <main><p>This browser has no WebGPU. Try a current Chrome or Edge.</p></main>;

  return (
    <main>
      <header>
        <h1>Pulse Chat</h1>
        <button type="button" onClick={() => clear()} disabled={!messages.length}>New chat</button>
      </header>

      <section aria-live="polite">
        {messages.length === 0 && <p>Ask something. The model runs on your own GPU, and the first message downloads it.</p>}
        {messages.map((m) => <p key={m.id} className={m.role}>{m.content}</p>)}
        {status === "loading" && <p role="status">Loading the model… {percent !== null && `${percent}%`}</p>}
        {status === "thinking" && <p role="status">Thinking…</p>}
        {error && <p role="alert">{error.message} <button type="button" onClick={() => void retry()}>Try again</button></p>}
      </section>

      <form onSubmit={submit}>
        <input value={draft} onChange={(e) => setDraft(e.target.value)} placeholder="Write a message" aria-label="Message" autoFocus />
        {isBusy ? <button type="button" onClick={stop}>Stop</button> : <button disabled={!draft.trim()}>Send</button>}
      </form>
    </main>
  );
}
