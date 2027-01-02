<script lang="ts">
  import { ICONS, type IconName } from "../core/icons";

  let { name }: { name: IconName } = $props();
</script>

<span class="ico">{@html ICONS[name]}</span>
