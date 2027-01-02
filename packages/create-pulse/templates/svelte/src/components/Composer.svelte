<script lang="ts">
  import { canSend, chat, type State } from "../core/controller";
  import { autosize, sends } from "../core/dom";
  import { placeholder, settingsSummary } from "../core/view";

  let { s }: { s: State } = $props();
  let prompt: HTMLTextAreaElement;
  const draft = $derived(s.draft);
  $effect(() => {
    void draft;
    autosize(prompt);
  });
  function onkeydown(e: KeyboardEvent) {
    if (!sends(e)) return;
    e.preventDefault();
    chat.send();
  }
  function onsubmit(e: SubmitEvent) {
    e.preventDefault();
    chat.send();
  }
</script>

<form id="composer" class="composer" {onsubmit}>
  <label for="prompt" class="sr-only">Message</label>
  <textarea id="prompt" bind:this={prompt} rows="1" placeholder={placeholder(s)} enterkeyhint="send" value={s.draft}
    oninput={(e) => chat.setDraft(e.currentTarget.value)} {onkeydown}></textarea>
  <div class="tools">
    <button id="model-button" class="tag" type="button" aria-haspopup="dialog" onclick={() => chat.openModels(true)}><span id="model-button-name">{s.selected.name}</span></button>
    <button id="settings-button" class="tag" type="button" aria-controls="settings" aria-expanded={s.settingsOpen} onclick={() => chat.openSettings(!s.settingsOpen)}>Settings<span id="prefs-now">{settingsSummary(s.settings)}</span></button>
    <span class="grow"></span>
    <button id="stop" class="btn primary" type="button" hidden={!s.generating} disabled={!s.generating} onclick={chat.stop}>Stop</button>
    <button id="send" class="btn primary" type="submit" hidden={s.generating} disabled={!canSend(s)}>Send</button>
  </div>
</form>
