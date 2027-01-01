<script lang="ts">
  import { paintStack } from "../core/art";
  import { chat, type State } from "../core/controller";
  import type { Button, stageView } from "../core/view";
  import Icon from "./Icon.svelte";

  // Which model, what it needs, and the button that loads it.
  let { s, view }: { s: State; view: ReturnType<typeof stageView> } = $props();
  let art: HTMLDivElement;
  $effect(() => paintStack(art, s.selected, view.arrived));
  const run = (button: Button) => chat.load({ save: button.run === "load" });
</script>

<div id="stage" class="stage" hidden={!view.shown}>
  <div class="stage-inner">
    <div id="stage-art" bind:this={art} class="stage-art" aria-hidden="true"></div>
    <div class="stage-say">
      <h2 id="stage-title">{view.title}</h2>
      <p id="stage-text" class="stage-text">{view.text}</p>
      <dl id="stage-facts" class="facts">{#each view.facts as [label, value] (label)}<div><dt>{label}</dt><dd>{value}</dd></div>{/each}</dl>
      <div id="meter" class="meter" hidden={!s.loading}>
        <div id="progress-bar" class="track" role="progressbar" aria-label="Model load progress" aria-valuemin="0" aria-valuemax="100"
          aria-valuenow={s.loading?.percent ?? 0} aria-valuetext={s.loading ? `${s.loading.label}, ${s.loading.percent}%` : undefined}>
          <div id="progress-fill" style:transform={`scaleX(${(s.loading?.percent ?? 0) / 100})`}></div>
        </div>
        <p class="meter-line"><span id="load-stage">{s.loading?.label}</span><span id="load-numbers">{s.loading?.numbers}</span></p>
      </div>
      <div class="stage-actions">
        <button id="load-btn" class="btn primary" type="button" hidden={!view.primary} onclick={() => view.primary && run(view.primary)}>
          {#if view.primary?.icon}<Icon name={view.primary.icon} />{/if}{view.primary?.label}
        </button>
        <button id="alt-btn" class="btn" type="button" hidden={!view.alt} onclick={() => view.alt && run(view.alt)}>{view.alt?.label}</button>
        <button id="more-btn" class="btn" type="button" aria-haspopup="dialog" hidden={!view.more} onclick={() => chat.openModels(true)}>Other models</button>
        <button id="cancel-btn" class="btn" type="button" hidden={!s.loading} onclick={chat.cancelLoad}>Cancel</button>
      </div>
      <ul id="stage-notes" class="stage-notes">{#each view.notes as note (note)}<li>{note}</li>{/each}</ul>
    </div>
  </div>
</div>
