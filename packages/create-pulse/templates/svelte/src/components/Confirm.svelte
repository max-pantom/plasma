<script lang="ts">
  import type { State } from "../core/controller";

  // Asks before a very large download or before deleting one.
  let { s }: { s: State } = $props();
  let dialog: HTMLDialogElement;
  const confirm = $derived(s.confirm);
  $effect(() => {
    if (!confirm || dialog.open) return;
    dialog.returnValue = "no";
    dialog.showModal();
  });
</script>

<dialog id="confirm" bind:this={dialog} class="confirm" aria-labelledby="confirm-title" onclose={() => s.confirm?.resolve(dialog.returnValue === "yes")}>
  <h2 id="confirm-title">{s.confirm?.title}</h2>
  <form method="dialog" class="panel-body">
    <div>{#each s.confirm?.lines ?? [] as line (line)}<p>{line}</p>{/each}</div>
    <div class="dialog-actions">
      <button class="btn" value="no">Not now</button>
      <button class="btn primary" value="yes">{s.confirm?.yes}</button>
    </div>
  </form>
</dialog>
