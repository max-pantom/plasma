<script lang="ts">
  import { APP_NAME, LOGO } from "../config";
  import { chat, type State } from "../core/controller";
  import { canFullscreen } from "../core/dom";

  let { s }: { s: State } = $props();
  const fullscreen = canFullscreen();
</script>

<div class="toolbar">
  {#if LOGO}<img class="home" src={LOGO} alt={APP_NAME} width="66" height="24">{:else}<span class="app-name">{APP_NAME}</span>{/if}
  <span id="run-note" class="run-note">{s.activity}</span>
  <span class="grow"></span>
  <button id="clear" class="tag" type="button" disabled={!s.messages.length || s.generating} onclick={chat.newChat}>New chat</button>
  <button id="widen" class="tag" type="button" hidden={s.fullscreen || !fullscreen} onclick={chat.toggleFullscreen}>Full screen</button>
  <button id="narrow" class="tag" type="button" hidden={!s.fullscreen} onclick={chat.toggleFullscreen}>Close</button>
</div>
