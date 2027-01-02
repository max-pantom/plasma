<script lang="ts">
  import { chat, type State } from "../core/controller";
  import { DIALS, LENGTHS, TONES, dialFill, dialText, tone, toneSettings } from "../core/view";

  let { s }: { s: State } = $props();
  const groups = $derived([
    { legend: "How it writes", name: "tone", options: TONES, current: tone(s.settings), pick: (v: string) => chat.changeSettings(toneSettings(v)) },
    { legend: "Longest reply", name: "len", options: LENGTHS, current: s.settings.max, pick: (max: string) => chat.changeSettings({ max }) },
  ]);
  function close() {
    chat.openSettings(false);
    document.getElementById("settings-button")?.focus();
  }
</script>

<form id="settings" class="prefs" aria-labelledby="prefs-title" hidden={!s.settingsOpen} onsubmit={(e) => e.preventDefault()}>
  <div class="pane-head">
    <h2 id="prefs-title">Settings</h2>
    <button id="prefs-reset" class="tag" type="button" onclick={chat.resetSettings}>Reset</button>
    <button id="prefs-close" class="tag" type="button" onclick={close}>Close</button>
  </div>
  <div class="prefs-body">
    {#each groups as group (group.name)}
      <fieldset>
        <legend>{group.legend}</legend>
        <div class="choices">
          {#each group.options as o (o.value)}
            <label>
              <input type="radio" name={group.name} value={o.value} checked={group.current === o.value} onchange={() => group.pick(o.value)}>
              <b>{o.name}</b><small>{o.about}</small>
            </label>
          {/each}
        </div>
      </fieldset>
    {/each}
    <label class="say">
      <span>Instructions</span>
      <textarea id="p-system" rows="3" placeholder="For example: Answer in one short paragraph." value={s.settings.system}
        oninput={(e) => chat.changeSettings({ system: e.currentTarget.value })}></textarea>
      <small>The model reads this before every message.</small>
    </label>
    <details class="tune">
      <summary>Exact numbers</summary>
      <div>
        {#each DIALS as d (d.id)}
          <label class="dial">
            <span>{d.label}</span>
            <output for={d.id}>{dialText(s.settings[d.key])}</output>
            <input id={d.id} type="range" min={d.min} max={d.max} step={d.step} value={s.settings[d.key]}
              style:--p={dialFill(s.settings[d.key], d.min, d.max)} oninput={(e) => chat.changeSettings({ [d.key]: e.currentTarget.value })}>
            <small>{d.about}</small>
          </label>
        {/each}
        <label class="dial">
          <span>Seed</span>
          <input id="p-seed" type="number" inputmode="numeric" min="0" step="1" placeholder="Random" value={s.settings.seed}
            oninput={(e) => chat.changeSettings({ seed: e.currentTarget.value })}>
          <small>The same number gives the same answer again.</small>
        </label>
      </div>
    </details>
  </div>
</form>
