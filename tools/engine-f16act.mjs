// Wrapper engine for bench/step2/bench.mjs --engine /repo/tools/engine-f16act.mjs
// Enables opt-in f16Activations without modifying bench/.
import { load as baseLoad } from "../pulse-wasm/js/pulse.js";

export function load(options) {
  return baseLoad({ ...options, f16Activations: true });
}
