import { defineConfig } from "vite";
export default defineConfig({
  base: "./", esbuild: { jsx: "automatic" },
  logLevel: "warn",
  build: { outDir: `dist-${process.env.ENTRY}`, target: "esnext", rollupOptions: { input: `${process.env.ENTRY}.html` } },
  worker: { format: "es" },
});
