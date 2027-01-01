<script lang="ts">
  import { onDestroy } from "svelte";
  import { createChat } from "@primitive8/pulse/chat";

  // Put any Qwen2-type GGUF model from Hugging Face here, as "hf:owner/repo".
  const MODEL = "qwen2.5-0.5b";

  const chat = createChat({ model: MODEL, system: "You are a helpful assistant.", worker: true });
  onDestroy(chat.destroy);
  let draft = $state("");

  function submit(event: SubmitEvent) {
    event.preventDefault();
    if ($chat.isBusy || !draft.trim()) return;
    void chat.send(draft); // the first message also loads the model
    draft = "";
  }
</script>

<main>
  <header>
    <h1>Pulse Chat</h1>
    <button type="button" disabled={!$chat.messages.length} onclick={() => chat.clear()}>New chat</button>
  </header>
  <section aria-live="polite">
    {#if !$chat.messages.length}<p>Ask something. The model runs on your own GPU, and the first message downloads it.</p>{/if}
    {#each $chat.messages as m (m.id)}<p class={m.role}>{m.content}</p>{/each}
    {#if $chat.status === "loading"}<p role="status">Loading the model… {$chat.percent !== null ? `${$chat.percent}%` : ""}</p>{/if}
    {#if $chat.status === "thinking"}<p role="status">Thinking…</p>{/if}
    {#if $chat.error}<p role="alert">{$chat.error.message} <button type="button" onclick={() => chat.retry()}>Try again</button></p>{/if}
  </section>
  <form onsubmit={submit}>
    <input bind:value={draft} placeholder="Write a message" aria-label="Message">
    {#if $chat.isBusy}<button type="button" onclick={chat.stop}>Stop</button>{:else}<button disabled={!draft.trim()}>Send</button>{/if}
  </form>
</main>
