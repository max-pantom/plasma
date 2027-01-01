import { defineConfig } from "vite";

export default defineConfig({
  optimizeDeps: {
    exclude: ["@primitive8/pulse"],
  },
});
