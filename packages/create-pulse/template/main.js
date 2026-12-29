import { Pulse } from "@primitive8/pulse";

let ai, chat;
const $ = id => document.getElementById(id);

if (!(await Pulse.supported())) {
  $("log").textContent = "This browser has no WebGPU.";
}

$("loadBtn").onclick = async () => {
  const localFile = $("file").files?.[0];
  const model = localFile || $("custom").value.trim() || $("model").value;
  $("loadBtn").disabled = true;
  $("bar").value = 0;
  $("log").textContent = "Loading…";
  try {
    if (ai) await ai.dispose?.();
    ai = await Pulse.load(model, {
      worker: true,
      onProgress: p => {
        if (p.total) $("bar").value = p.loaded / p.total;
      },
    });
    chat = ai.chat({ system: "You are a helpful assistant." });
    $("bar").value = 1;
    $("msg").disabled = false;
    $("sendBtn").disabled = false;
    $("log").textContent = `Ready: ${ai.info().model}`;
  } catch (e) {
    $("log").textContent = e.message;
  } finally {
    $("loadBtn").disabled = false;
  }
};

$("form").onsubmit = async e => {
  e.preventDefault();
  if (!chat) return;
  const text = $("msg").value.trim();
  if (!text) return;
  $("msg").value = "";
  $("sendBtn").disabled = true;
  const userLine = document.createElement("p");
  userLine.textContent = `You: ${text}`;
  const out = document.createElement("p");
  out.textContent = "AI: ";
  $("log").append(userLine, out);
  try {
    for await (const word of chat.stream(text)) out.textContent += word;
  } catch (err) {
    out.textContent += `\n[error: ${err.message}]`;
  } finally {
    $("sendBtn").disabled = false;
    $("msg").focus();
  }
};
