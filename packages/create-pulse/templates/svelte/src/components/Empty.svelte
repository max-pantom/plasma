<script lang="ts">
  import { EXAMPLES, type ModelOption } from "../config";
  import { paintStack } from "../core/art";
  import { chat } from "../core/controller";

  // What the window shows once a model is loaded and nothing has been said.
  let { model }: { model: ModelOption } = $props();
  let art: HTMLDivElement;
  $effect(() => paintStack(art, model, 1, true));
</script>

<div class="empty">
  <div bind:this={art} class="empty-art" aria-hidden="true"></div>
  <h2>The model is loaded.</h2>
  <p>It runs on this device. Small models make mistakes, so check anything that matters.</p>
  <div class="examples">
    {#each EXAMPLES as text (text)}<button type="button" class="btn" onclick={() => chat.useExample(text)}>{text}</button>{/each}
  </div>
</div>
