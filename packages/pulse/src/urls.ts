// Where the package's own files are. Each URL is written as `new URL("literal", import.meta.url)` so that bundlers
// (Vite, webpack 5, Parcel, Rollup with a plugin) find the file, copy it into the build and rewrite the path.
export function packageAssets(): { wasm: string; tokenizer: string } {
  return {
    wasm: new URL("./engine/pulse.wasm", import.meta.url).href,
    tokenizer: new URL("./qwen2.5.tokenizer.json", import.meta.url).href,
  };
}
