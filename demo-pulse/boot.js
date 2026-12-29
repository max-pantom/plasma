// Applies saved display choices before the first paint (a classic script in <head>).
(() => {
  const root = document.documentElement;
  const get = (key) => { try { return localStorage.getItem(key); } catch { return null; } };
  const query = new URLSearchParams(location.search).get("theme");
  const theme = query || get("theme");
  if (["blood", "light", "dark", "flame"].includes(theme)) root.dataset.theme = theme;
  if (get("pulse-motion") === "off") root.dataset.motion = "off";
  if (get("pulse-font") === "mono") root.dataset.font = "mono";
  const size = get("pulse-text");
  if (size === "1" || size === "2") root.dataset.text = size;
})();
