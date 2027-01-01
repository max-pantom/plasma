<script lang="ts">
  import { chat, type Turn } from "../core/controller";
  import { renderMarkdown } from "../core/markdown";
  import Icon from "./Icon.svelte";

  let { turn, last, ready }: { turn: Turn; last: boolean; ready: boolean } = $props();
  let body: HTMLDivElement;
  // Answers are Markdown. It is drawn by hand so that only the blocks that changed are replaced while streaming.
  $effect(() => {
    const { role, content, streaming } = turn;
    if (role === "user") body.textContent = content;
    else if (!content && !streaming) body.textContent = "(no answer)";
    else renderMarkdown(body, content, { copy: chat.copy });
  });
</script>

<article class={["turn", turn.role]}>
  <h3>{turn.who}</h3>
  <div bind:this={body} class={["body", { streaming: turn.streaming }]}></div>
  {#if turn.role === "assistant" && !turn.streaming}
    <div class="turn-foot">
      {#if turn.content}<button type="button" class="btn sm" onclick={(e) => chat.copy(turn.content, e.currentTarget)}><Icon name="copy" /><span class="label">Copy</span></button>{/if}
      {#if last}<button type="button" class="btn sm" disabled={!ready} onclick={chat.retry}><Icon name="refresh" /><span class="label">Retry</span></button>{/if}
      {#if turn.note}<span class="turn-note">{turn.note}</span>{/if}
    </div>
  {/if}
</article>
