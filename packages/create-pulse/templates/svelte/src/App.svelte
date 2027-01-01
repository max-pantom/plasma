<script lang="ts">
  import { onMount } from "svelte";
  import Alerts from "./components/Alerts.svelte";
  import Composer from "./components/Composer.svelte";
  import Confirm from "./components/Confirm.svelte";
  import Models from "./components/Models.svelte";
  import Settings from "./components/Settings.svelte";
  import Stage from "./components/Stage.svelte";
  import StatusBar from "./components/StatusBar.svelte";
  import Toolbar from "./components/Toolbar.svelte";
  import Transcript from "./components/Transcript.svelte";
  import { chat } from "./core/controller";
  import { mountRays } from "./core/rays";
  import { stageView } from "./core/view";

  // `chat` is a Svelte store: $chat is its state, and the actions are on chat itself.
  const view = $derived(stageView($chat));
  let rays: HTMLDivElement;

  onMount(() => {
    void chat.start();
    return mountRays(rays);
  });
</script>

<div bind:this={rays} class="rays"></div>
<main>
  <section id="app" class={["app", { picking: view.picking }]} aria-label="Chat with a model on your device">
    <Models s={$chat} />
    <div class="chat">
      <Toolbar s={$chat} />
      <Alerts s={$chat} />
      <div class="view">
        <Stage s={$chat} {view} />
        <Transcript s={$chat} hidden={view.shown} />
      </div>
      <Composer s={$chat} />
    </div>
    <Settings s={$chat} />
    <StatusBar s={$chat} />
  </section>
</main>
<Confirm s={$chat} />
<p id="sr" class="sr-only" role="status" aria-live="polite"></p>
