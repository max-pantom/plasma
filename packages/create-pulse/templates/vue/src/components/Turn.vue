<script setup lang="ts">
import { onMounted, useTemplateRef, watch } from "vue";
import { chat, type Turn } from "../core/controller";
import { renderMarkdown } from "../core/markdown";
import Icon from "./Icon.vue";

const props = defineProps<{ turn: Turn; last: boolean; ready: boolean }>();
const body = useTemplateRef<HTMLDivElement>("body");
// Answers are Markdown. It is drawn by hand so that only the blocks that changed are replaced while streaming.
function draw() {
  const el = body.value!, { role, content, streaming } = props.turn;
  if (role === "user") el.textContent = content;
  else if (!content && !streaming) el.textContent = "(no answer)";
  else renderMarkdown(el, content, { copy: chat.copy });
}
onMounted(draw);
watch(() => props.turn, draw, { flush: "post" });
</script>

<template>
  <article :class="['turn', turn.role]">
    <h3>{{ turn.who }}</h3>
    <div ref="body" :class="['body', { streaming: turn.streaming }]" />
    <div v-if="turn.role === 'assistant' && !turn.streaming" class="turn-foot">
      <button v-if="turn.content" type="button" class="btn sm" @click="chat.copy(turn.content, $event.currentTarget as Element)"><Icon name="copy" /><span class="label">Copy</span></button>
      <button v-if="last" type="button" class="btn sm" :disabled="!ready" @click="chat.retry()"><Icon name="refresh" /><span class="label">Retry</span></button>
      <span v-if="turn.note" class="turn-note">{{ turn.note }}</span>
    </div>
  </article>
</template>
