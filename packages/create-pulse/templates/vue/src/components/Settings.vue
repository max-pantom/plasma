<script setup lang="ts">
import { computed } from "vue";
import { chat, type Settings, type State } from "../core/controller";
import { DIALS, LENGTHS, TONES, dialFill, dialText, tone, toneSettings } from "../core/view";

const props = defineProps<{ s: State }>();
const groups = computed(() => [
  { legend: "How it writes", name: "tone", options: TONES, current: tone(props.s.settings), pick: (v: string) => chat.changeSettings(toneSettings(v)) },
  { legend: "Longest reply", name: "len", options: LENGTHS, current: props.s.settings.max, pick: (max: string) => chat.changeSettings({ max }) },
]);
const change = (key: keyof Settings, e: Event) => chat.changeSettings({ [key]: (e.target as HTMLInputElement).value });
function close() {
  chat.openSettings(false);
  document.getElementById("settings-button")?.focus();
}
</script>

<template>
  <form id="settings" class="prefs" aria-labelledby="prefs-title" :hidden="!s.settingsOpen" @submit.prevent>
    <div class="pane-head">
      <h2 id="prefs-title">Settings</h2>
      <button id="prefs-reset" class="tag" type="button" @click="chat.resetSettings()">Reset</button>
      <button id="prefs-close" class="tag" type="button" @click="close">Close</button>
    </div>
    <div class="prefs-body">
      <fieldset v-for="group in groups" :key="group.name">
        <legend>{{ group.legend }}</legend>
        <div class="choices">
          <label v-for="o in group.options" :key="o.value">
            <input type="radio" :name="group.name" :value="o.value" :checked="group.current === o.value" @change="group.pick(o.value)">
            <b>{{ o.name }}</b><small>{{ o.about }}</small>
          </label>
        </div>
      </fieldset>
      <label class="say">
        <span>Instructions</span>
        <textarea id="p-system" rows="3" placeholder="For example: Answer in one short paragraph." :value="s.settings.system" @input="change('system', $event)" />
        <small>The model reads this before every message.</small>
      </label>
      <details class="tune">
        <summary>Exact numbers</summary>
        <div>
          <label v-for="d in DIALS" :key="d.id" class="dial">
            <span>{{ d.label }}</span>
            <output :for="d.id">{{ dialText(s.settings[d.key]) }}</output>
            <input :id="d.id" type="range" :min="d.min" :max="d.max" :step="d.step" :value="s.settings[d.key]"
              :style="{ '--p': dialFill(s.settings[d.key], d.min, d.max) }" @input="change(d.key, $event)">
            <small>{{ d.about }}</small>
          </label>
          <label class="dial">
            <span>Seed</span>
            <input id="p-seed" type="number" inputmode="numeric" min="0" step="1" placeholder="Random" :value="s.settings.seed" @input="change('seed', $event)">
            <small>The same number gives the same answer again.</small>
          </label>
        </div>
      </details>
    </div>
  </form>
</template>
