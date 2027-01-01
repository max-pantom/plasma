<script setup lang="ts">
import { computed, onMounted, onUnmounted, useTemplateRef } from "vue";
import Alerts from "./components/Alerts.vue";
import Composer from "./components/Composer.vue";
import Confirm from "./components/Confirm.vue";
import Models from "./components/Models.vue";
import Settings from "./components/Settings.vue";
import Stage from "./components/Stage.vue";
import StatusBar from "./components/StatusBar.vue";
import Toolbar from "./components/Toolbar.vue";
import Transcript from "./components/Transcript.vue";
import { chat } from "./core/controller";
import { mountRays } from "./core/rays";
import { stageView } from "./core/view";
import { useChat } from "./useChat";

const s = useChat();
const view = computed(() => stageView(s.value));
const rays = useTemplateRef<HTMLDivElement>("rays");
let unmountRays: (() => void) | undefined;
onMounted(() => { unmountRays = mountRays(rays.value!); void chat.start(); });
onUnmounted(() => unmountRays?.());
</script>

<template>
  <div ref="rays" class="rays" />
  <main>
    <section id="app" :class="['app', { picking: view.picking }]" aria-label="Chat with a model on your device">
      <Models :s="s" />
      <div class="chat">
        <Toolbar :s="s" />
        <Alerts :s="s" />
        <div class="view">
          <Stage :s="s" :view="view" />
          <Transcript :s="s" :hidden="view.shown" />
        </div>
        <Composer :s="s" />
      </div>
      <Settings :s="s" />
      <StatusBar :s="s" />
    </section>
  </main>
  <Confirm :s="s" />
  <p id="sr" class="sr-only" role="status" aria-live="polite" />
</template>
