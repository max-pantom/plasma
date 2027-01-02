<script setup lang="ts">
import { onMounted, useTemplateRef } from "vue";
import { EXAMPLES, type ModelOption } from "../config";
import { paintStack } from "../core/art";
import { chat } from "../core/controller";

// What the window shows once a model is loaded and nothing has been said.
const props = defineProps<{ model: ModelOption }>();
const art = useTemplateRef<HTMLDivElement>("art");
onMounted(() => paintStack(art.value!, props.model, 1, true));
</script>

<template>
  <div class="empty">
    <div ref="art" class="empty-art" aria-hidden="true" />
    <h2>The model is loaded.</h2>
    <p>It runs on this device. Small models make mistakes, so check anything that matters.</p>
    <div class="examples">
      <button v-for="text in EXAMPLES" :key="text" type="button" class="btn" @click="chat.useExample(text)">{{ text }}</button>
    </div>
  </div>
</template>
