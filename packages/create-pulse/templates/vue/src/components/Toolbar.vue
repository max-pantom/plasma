<script setup lang="ts">
import { APP_NAME, LOGO } from "../config";
import { chat, type State } from "../core/controller";
import { canFullscreen } from "../core/dom";

defineProps<{ s: State }>();
const fullscreen = canFullscreen();
</script>

<template>
  <div class="toolbar">
    <img v-if="LOGO" class="home" :src="LOGO" :alt="APP_NAME" width="66" height="24">
    <span v-else class="app-name">{{ APP_NAME }}</span>
    <span id="run-note" class="run-note">{{ s.activity }}</span>
    <span class="grow" />
    <button id="clear" class="tag" type="button" :disabled="!s.messages.length || s.generating" @click="chat.newChat()">New chat</button>
    <button id="widen" class="tag" type="button" :hidden="s.fullscreen || !fullscreen" @click="chat.toggleFullscreen()">Full screen</button>
    <button id="narrow" class="tag" type="button" :hidden="!s.fullscreen" @click="chat.toggleFullscreen()">Close</button>
  </div>
</template>
