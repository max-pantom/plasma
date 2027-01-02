<script lang="ts">
  import { canSend, chat, type State } from "../core/controller";
  import { follower } from "../core/dom";
  import Empty from "./Empty.svelte";
  import Icon from "./Icon.svelte";
  import Turn from "./Turn.svelte";

  let { s, hidden }: { s: State; hidden: boolean } = $props();
  let log: HTMLDivElement;
  let away = $state(false);
  const follow = follower((isAway) => { away = isAway; });
  const count = $derived(s.messages.length);
  const messages = $derived(s.messages);
  // Runs after the page has been updated.
  $effect(() => {
    void messages;
    if (!hidden) follow.changed(log, count);
  });
</script>

<!-- svelte-ignore a11y_no_noninteractive_tabindex (the log scrolls, so the keyboard has to reach it) -->
<div id="transcript" bind:this={log} class="transcript" tabindex="0" role="log" aria-live="off" aria-label="Conversation" {hidden} onscroll={() => follow.scrolled(log)}>
  {#if !s.messages.length && s.engine}<Empty model={s.engine} />{/if}
  {#each s.messages as turn, i (turn.id)}
    <Turn {turn} last={i === s.messages.length - 1} ready={canSend(s)} />
    {#if s.fullAfter === turn.id}
      <div class="context-note">
        <p>This chat filled the model's memory, so its oldest messages are no longer sent to it.</p>
        <button type="button" class="btn sm" onclick={chat.newChat}><Icon name="edit" /><span class="label">Start a new chat</span></button>
      </div>
    {/if}
  {/each}
</div>
<button id="jump" class="tag jump" type="button" hidden={hidden || !away} onclick={() => follow.jump(log)}>Latest ↓</button>
