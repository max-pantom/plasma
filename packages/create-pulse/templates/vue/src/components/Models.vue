<script setup lang="ts">
import { computed, useTemplateRef, watch } from "vue";
import { chat, type State } from "../core/controller";
import { modelRows, storageLine } from "../core/view";
import Icon from "./Icon.vue";

const props = defineProps<{ s: State }>();
const rows = computed(() => modelRows(props.s));
const dialog = useTemplateRef<HTMLDialogElement>("dialog");
watch(() => props.s.modelsOpen, (open) => {
  const el = dialog.value!;
  if (open && !el.open) el.showModal();
  else if (!open && el.open) el.close();
}, { flush: "post" });
</script>

<template>
  <dialog id="shelf" ref="dialog" class="shelf" aria-labelledby="shelf-title" @close="chat.openModels(false)" @click.self="chat.openModels(false)">
    <div class="pane-head">
      <h2 id="shelf-title">Models</h2>
      <button id="shelf-close" class="tag" type="button" @click="chat.openModels(false)">Close</button>
    </div>
    <ul id="model-list" aria-labelledby="shelf-title">
      <li v-for="row in rows" :key="row.model.id">
        <button type="button" class="model" :aria-pressed="row.selected" :disabled="row.disabled" @click="chat.selectModel(row.model)">
          <span class="model-text">
            <span class="model-name">{{ row.model.name }}</span>
            <span class="model-use">{{ row.model.about }}</span>
            <span class="model-meta">{{ row.download }}</span>
            <span v-if="row.tag" class="chip">{{ row.tag }}</span>
          </span>
        </button>
        <button v-if="row.deleteLabel" type="button" class="btn sm delete" :disabled="Boolean(s.loading)" :aria-label="`${row.deleteLabel}: ${row.model.name}`" @click="chat.deleteModel(row.model)">
          <Icon name="trash" />{{ row.deleteLabel }}
        </button>
      </li>
    </ul>
    <p id="storage-line" class="storage-line">{{ storageLine(s) }}</p>
  </dialog>
</template>
