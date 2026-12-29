// Runs the Pulse engine in a Web Worker so that loading and generating never block the page.
// Started by Pulse.load(name, { worker: true }); the protocol is private to this package.
import * as pulse from "./engine/pulse-wasm/js/pulse.js";
import { withKernels } from "./assets.js";

let engine = null;
const jobs = new Map();

const send = (message) => self.postMessage(message);
const failure = (error) => ({ name: error?.name ?? "Error", message: error?.message ?? String(error) });

self.onmessage = async ({ data }) => {
  const { id, type } = data;
  if (type === "abort") return void jobs.get(id)?.abort();
  if (type === "unload") { engine?.unload(); engine = null; return; }
  const controller = new AbortController();
  jobs.set(id, controller);
  try {
    if (type === "load") {
      if (engine) throw new Error("Pulse worker already has a model loaded");
      const { options, kernels } = data;
      engine = await withKernels(kernels, (kernelsUrl) => pulse.load({
        ...options, kernelsUrl, signal: controller.signal,
        onProgress: (value) => send({ id, type: "progress", value }),
      }));
      engine.lost.then((error) => send({ type: "lost", error: failure(error) }));
      send({ id, type: "result", value: engine.info() });
    } else if (type === "generate") {
      const value = await engine.generate({
        ...data.options, signal: controller.signal,
        onToken: (token) => send({ id, type: "token", value: token }),
      });
      send({ id, type: "result", value });
    }
  } catch (error) {
    send({ id, type: "error", error: failure(error) });
  } finally {
    jobs.delete(id);
  }
};
