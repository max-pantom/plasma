<script setup lang="ts">
import { useTemplateRef, watch } from "vue";
import { coreMarks } from "../core/art";
import type { State } from "../core/controller";
import { beatCore, tracePath } from "../core/dom";

// Numbers measured in this tab.
const props = defineProps<{ s: State }>();
const core = coreMarks();
const mark = useTemplateRef<HTMLSpanElement>("mark");
watch(() => props.s.beats, (beats) => beatCore(mark.value!, beats), { flush: "post" });
</script>

<template>
  <div class="statusbar" aria-label="Measured in this tab">
    <span><b id="s-tps">{{ s.stats.tps }}</b> tokens/s</span>
    <span><b id="s-ttft">{{ s.stats.ttft }}</b> first token</span>
    <span class="opt"><b id="s-load">{{ s.stats.load }}</b> load</span>
    <span class="opt"><b id="s-size">{{ s.stats.size }}</b> weights</span>
    <span id="load-detail" class="opt">{{ s.stats.detail }}</span>
    <span id="core" ref="mark" aria-hidden="true" :hidden="!s.engine" v-html="core" />
    <svg id="trace" viewBox="0 0 96 16" preserveAspectRatio="none" aria-hidden="true"><path :d="tracePath(s.beats)" /></svg>
  </div>
</template>
