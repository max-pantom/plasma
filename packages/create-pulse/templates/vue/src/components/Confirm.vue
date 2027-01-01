<script setup lang="ts">
import { useTemplateRef, watch } from "vue";
import type { State } from "../core/controller";

// Asks before a very large download or before deleting one.
const props = defineProps<{ s: State }>();
const dialog = useTemplateRef<HTMLDialogElement>("dialog");
watch(() => props.s.confirm, (confirm) => {
  const el = dialog.value!;
  if (!confirm || el.open) return;
  el.returnValue = "no";
  el.showModal();
}, { flush: "post" });
</script>

<template>
  <dialog id="confirm" ref="dialog" class="confirm" aria-labelledby="confirm-title" @close="s.confirm?.resolve(dialog!.returnValue === 'yes')">
    <h2 id="confirm-title">{{ s.confirm?.title }}</h2>
    <form method="dialog" class="panel-body">
      <div><p v-for="line in s.confirm?.lines" :key="line">{{ line }}</p></div>
      <div class="dialog-actions">
        <button class="btn" value="no">Not now</button>
        <button class="btn primary" value="yes">{{ s.confirm?.yes }}</button>
      </div>
    </form>
  </dialog>
</template>
