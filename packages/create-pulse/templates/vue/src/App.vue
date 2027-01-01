<script setup lang="ts">
import { ref } from "vue";
import { usePulseChat } from "@primitive8/pulse/vue";

// Put any Qwen2-type GGUF model from Hugging Face here, as "hf:owner/repo".
const MODEL = "qwen2.5-0.5b";

const draft = ref("");
const { messages, status, percent, error, isBusy, send, stop, retry, clear } = usePulseChat({
  model: MODEL,
  system: "You are a helpful assistant.",
  worker: true,
});

function submit() {
  if (isBusy.value || !draft.value.trim()) return;
  void send(draft.value); // the first message also loads the model
  draft.value = "";
}
</script>

<template>
  <main v-if="status === 'unsupported'"><p>This browser has no WebGPU. Try a current Chrome or Edge.</p></main>
  <main v-else>
    <header>
      <h1>Pulse Chat</h1>
      <button type="button" :disabled="!messages.length" @click="clear()">New chat</button>
    </header>
    <section aria-live="polite">
      <p v-if="!messages.length">Ask something. The model runs on your own GPU, and the first message downloads it.</p>
      <p v-for="m in messages" :key="m.id" :class="m.role">{{ m.content }}</p>
      <p v-if="status === 'loading'" role="status">Loading the model… <template v-if="percent !== null">{{ percent }}%</template></p>
      <p v-if="status === 'thinking'" role="status">Thinking…</p>
      <p v-if="error" role="alert">{{ error.message }} <button type="button" @click="retry()">Try again</button></p>
    </section>
    <form @submit.prevent="submit">
      <input v-model="draft" placeholder="Write a message" aria-label="Message" autofocus>
      <button v-if="isBusy" type="button" @click="stop()">Stop</button>
      <button v-else :disabled="!draft.trim()">Send</button>
    </form>
  </main>
</template>
