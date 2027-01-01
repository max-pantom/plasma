import { defineConfig } from "vite";
import vue from "@vitejs/plugin-vue";

export default defineConfig({
  plugins: [vue()],
  // Keeps the files Pulse ships next to its code in `npm run dev`.
  optimizeDeps: { exclude: ["@primitive8/pulse"] },
});
