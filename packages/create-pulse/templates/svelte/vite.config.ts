import { defineConfig } from "vite";
import { svelte } from "@sveltejs/vite-plugin-svelte";

export default defineConfig({
  plugins: [svelte()],
  // Keeps the files Pulse ships next to its code in `npm run dev`.
  optimizeDeps: { exclude: ["@primitive8/pulse"] },
});
