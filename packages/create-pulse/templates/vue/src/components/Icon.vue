<script setup lang="ts">
import { ICONS, type IconName } from "../core/icons";

defineProps<{ name: IconName }>();
</script>

<template>
  <span class="ico" v-html="ICONS[name]" />
</template>
