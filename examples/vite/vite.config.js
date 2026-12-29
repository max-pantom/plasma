import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  // Only for `vite dev`: keep Vite from pre-bundling the packages, so that the files they ship
  // (pulse.wasm, the tokenizer, cell.wasm) stay next to the code that loads them. `vite build` needs nothing.
  optimizeDeps: { exclude: ["@primitive8/pulse", "@primitive8/cell"] },
});
