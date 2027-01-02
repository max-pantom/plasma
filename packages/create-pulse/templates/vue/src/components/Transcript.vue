<script setup lang="ts">
import { onMounted, ref, useTemplateRef, watch } from "vue";
import { canSend, chat, type State } from "../core/controller";
import { follower } from "../core/dom";
import Empty from "./Empty.vue";
import Icon from "./Icon.vue";
import Turn from "./Turn.vue";

const props = defineProps<{ s: State; hidden: boolean }>();
const log = useTemplateRef<HTMLDivElement>("log");
const away = ref(false);
const follow = follower((isAway) => { away.value = isAway; });
const keepUp = () => { if (!props.hidden) follow.changed(log.value!, props.s.messages.length); };
onMounted(keepUp);
watch(() => [props.hidden, props.s.messages, props.s.fullAfter], keepUp, { flush: "post" });
</script>

<template>
  <div id="transcript" ref="log" class="transcript" tabindex="0" role="log" aria-live="off" aria-label="Conversation" :hidden="hidden" @scroll="follow.scrolled(log!)">
    <Empty v-if="!s.messages.length && s.engine" :model="s.engine" />
    <template v-for="(turn, i) in s.messages" :key="turn.id">
      <Turn :turn="turn" :last="i === s.messages.length - 1" :ready="canSend(s)" />
      <div v-if="s.fullAfter === turn.id" class="context-note">
        <p>This chat filled the model's memory, so its oldest messages are no longer sent to it.</p>
        <button type="button" class="btn sm" @click="chat.newChat()"><Icon name="edit" /><span class="label">Start a new chat</span></button>
      </div>
    </template>
  </div>
  <button id="jump" class="tag jump" type="button" :hidden="hidden || !away" @click="follow.jump(log!)">Latest ↓</button>
</template>
