import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  // Keeps the files Pulse ships next to its code in `npm run dev`.
  optimizeDeps: { exclude: ["@primitive8/pulse"] },
});
