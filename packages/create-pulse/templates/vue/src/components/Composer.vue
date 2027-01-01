<script setup lang="ts">
import { onMounted, useTemplateRef, watch } from "vue";
import { canSend, chat, type State } from "../core/controller";
import { autosize, sends } from "../core/dom";
import { placeholder, settingsSummary } from "../core/view";

const props = defineProps<{ s: State }>();
const prompt = useTemplateRef<HTMLTextAreaElement>("prompt");
const grow = () => autosize(prompt.value!);
onMounted(grow);
watch(() => props.s.draft, grow, { flush: "post" });
function onKeydown(e: KeyboardEvent) {
  if (!sends(e)) return;
  e.preventDefault();
  chat.send();
}
</script>

<template>
  <form id="composer" class="composer" @submit.prevent="chat.send()">
    <label for="prompt" class="sr-only">Message</label>
    <textarea id="prompt" ref="prompt" rows="1" :placeholder="placeholder(s)" enterkeyhint="send" :value="s.draft"
      @input="chat.setDraft(($event.target as HTMLTextAreaElement).value)" @keydown="onKeydown" />
    <div class="tools">
      <button id="model-button" class="tag" type="button" aria-haspopup="dialog" @click="chat.openModels(true)"><span id="model-button-name">{{ s.selected.name }}</span></button>
      <button id="settings-button" class="tag" type="button" aria-controls="settings" :aria-expanded="s.settingsOpen" @click="chat.openSettings(!s.settingsOpen)">Settings<span id="prefs-now">{{ settingsSummary(s.settings) }}</span></button>
      <span class="grow" />
      <button id="stop" class="btn primary" type="button" :hidden="!s.generating" :disabled="!s.generating" @click="chat.stop()">Stop</button>
      <button id="send" class="btn primary" type="submit" :hidden="s.generating" :disabled="!canSend(s)">Send</button>
    </div>
  </form>
</template>
