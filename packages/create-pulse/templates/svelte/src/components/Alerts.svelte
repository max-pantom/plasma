<script lang="ts">
  import { chat, type State } from "../core/controller";
  import { reloadLabel } from "../core/view";
  import Icon from "./Icon.svelte";

  let { s }: { s: State } = $props();
</script>

<div class="alerts">
  <div id="device-lost" class="alert" role="alert" hidden={!s.deviceLost}>
    <Icon name="warning" />
    <p><b>The GPU reset.</b> Browsers do this when graphics memory runs short or a driver restarts. Your chat is still here.</p>
    <button id="reload-btn" class="btn sm" type="button" onclick={() => chat.load()}><Icon name="refresh" />{reloadLabel(s)}</button>
  </div>
  <div id="error-box" class="alert" hidden={!s.error}>
    <Icon name="warning" />
    <p id="error" role="alert">{s.error}</p>
    <button id="error-close" class="btn sm icon" type="button" aria-label="Dismiss" onclick={chat.dismissError}><Icon name="close" /></button>
  </div>
</div>
