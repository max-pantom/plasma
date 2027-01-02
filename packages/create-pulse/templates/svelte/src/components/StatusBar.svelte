<script lang="ts">
  import { coreMarks } from "../core/art";
  import type { State } from "../core/controller";
  import { beatCore, tracePath } from "../core/dom";

  // Numbers measured in this tab.
  let { s }: { s: State } = $props();
  const core = coreMarks();
  let mark: HTMLSpanElement;
  const beats = $derived(s.beats);
  $effect(() => beatCore(mark, beats));
</script>

<div class="statusbar" aria-label="Measured in this tab">
  <span><b id="s-tps">{s.stats.tps}</b> tokens/s</span>
  <span><b id="s-ttft">{s.stats.ttft}</b> first token</span>
  <span class="opt"><b id="s-load">{s.stats.load}</b> load</span>
  <span class="opt"><b id="s-size">{s.stats.size}</b> weights</span>
  <span id="load-detail" class="opt">{s.stats.detail}</span>
  <span id="core" bind:this={mark} aria-hidden="true" hidden={!s.engine}>{@html core}</span>
  <svg id="trace" viewBox="0 0 96 16" preserveAspectRatio="none" aria-hidden="true"><path d={tracePath(s.beats)} /></svg>
</div>
