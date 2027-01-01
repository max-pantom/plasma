<script lang="ts">
  import { chat, type State } from "../core/controller";
  import { modelRows, storageLine } from "../core/view";
  import Icon from "./Icon.svelte";

  let { s }: { s: State } = $props();
  let dialog: HTMLDialogElement;
  const open = $derived(s.modelsOpen);
  $effect(() => {
    if (open && !dialog.open) dialog.showModal();
    else if (!open && dialog.open) dialog.close();
  });
</script>

<!-- svelte-ignore a11y_click_events_have_key_events, a11y_no_noninteractive_element_interactions (a click on the backdrop; Escape is native) -->
<dialog id="shelf" bind:this={dialog} class="shelf" aria-labelledby="shelf-title" onclose={() => chat.openModels(false)}
  onclick={(e) => { if (e.target === dialog) chat.openModels(false); }}>
  <div class="pane-head">
    <h2 id="shelf-title">Models</h2>
    <button id="shelf-close" class="tag" type="button" onclick={() => chat.openModels(false)}>Close</button>
  </div>
  <ul id="model-list" aria-labelledby="shelf-title">
    {#each modelRows(s) as row (row.model.id)}
      <li>
        <button type="button" class="model" aria-pressed={row.selected} disabled={row.disabled} onclick={() => chat.selectModel(row.model)}>
          <span class="model-text">
            <span class="model-name">{row.model.name}</span>
            <span class="model-use">{row.model.about}</span>
            <span class="model-meta">{row.download}</span>
            {#if row.tag}<span class="chip">{row.tag}</span>{/if}
          </span>
        </button>
        {#if row.deleteLabel}
          <button type="button" class="btn sm delete" disabled={Boolean(s.loading)} aria-label={`${row.deleteLabel}: ${row.model.name}`} onclick={() => chat.deleteModel(row.model)}>
            <Icon name="trash" />{row.deleteLabel}
          </button>
        {/if}
      </li>
    {/each}
  </ul>
  <p id="storage-line" class="storage-line">{storageLine(s)}</p>
</dialog>
