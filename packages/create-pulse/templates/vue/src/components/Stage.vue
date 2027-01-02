<script setup lang="ts">
import { onMounted, onUpdated, useTemplateRef } from "vue";
import { paintStack } from "../core/art";
import { chat, type State } from "../core/controller";
import type { Button, stageView } from "../core/view";
import Icon from "./Icon.vue";

// Which model, what it needs, and the button that loads it.
const props = defineProps<{ s: State; view: ReturnType<typeof stageView> }>();
const art = useTemplateRef<HTMLDivElement>("art");
const paint = () => paintStack(art.value!, props.s.selected, props.view.arrived);
onMounted(paint);
onUpdated(paint);
const run = (button: Button) => chat.load({ save: button.run === "load" });
</script>

<template>
  <div id="stage" class="stage" :hidden="!view.shown">
    <div class="stage-inner">
      <div id="stage-art" ref="art" class="stage-art" aria-hidden="true" />
      <div class="stage-say">
        <h2 id="stage-title">{{ view.title }}</h2>
        <p id="stage-text" class="stage-text">{{ view.text }}</p>
        <dl id="stage-facts" class="facts">
          <div v-for="[label, value] in view.facts" :key="label"><dt>{{ label }}</dt><dd>{{ value }}</dd></div>
        </dl>
        <div id="meter" class="meter" :hidden="!s.loading">
          <div id="progress-bar" class="track" role="progressbar" aria-label="Model load progress" aria-valuemin="0" aria-valuemax="100"
            :aria-valuenow="s.loading?.percent ?? 0" :aria-valuetext="s.loading ? `${s.loading.label}, ${s.loading.percent}%` : undefined">
            <div id="progress-fill" :style="{ transform: `scaleX(${(s.loading?.percent ?? 0) / 100})` }" />
          </div>
          <p class="meter-line"><span id="load-stage">{{ s.loading?.label }}</span><span id="load-numbers">{{ s.loading?.numbers }}</span></p>
        </div>
        <div class="stage-actions">
          <button id="load-btn" class="btn primary" type="button" :hidden="!view.primary" @click="view.primary && run(view.primary)">
            <Icon v-if="view.primary?.icon" :name="view.primary.icon" />{{ view.primary?.label }}
          </button>
          <button id="alt-btn" class="btn" type="button" :hidden="!view.alt" @click="view.alt && run(view.alt)">{{ view.alt?.label }}</button>
          <button id="more-btn" class="btn" type="button" aria-haspopup="dialog" :hidden="!view.more" @click="chat.openModels(true)">Other models</button>
          <button id="cancel-btn" class="btn" type="button" :hidden="!s.loading" @click="chat.cancelLoad()">Cancel</button>
        </div>
        <ul id="stage-notes" class="stage-notes"><li v-for="note in view.notes" :key="note">{{ note }}</li></ul>
      </div>
    </div>
  </div>
</template>
