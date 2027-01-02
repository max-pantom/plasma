// Runs the Pulse engine in a Web Worker so that loading and generating never block the page.
// Started by Pulse.load(name, { worker: true }); the protocol is private to this package.
import { constrain } from "../../../pulse-wasm/js/json.ts";
import * as pulse from "../../../pulse-wasm/js/pulse.ts";
import { withKernels } from "./assets.ts";
import type { FromWorker, ToWorker } from "./protocol.ts";

let engine: pulse.Engine | null = null;
const jobs = new Map<number, AbortController>();

const send = (message: FromWorker) => self.postMessage(message);
const failure = (error: any) => ({ name: error?.name ?? "Error", message: error?.message ?? String(error) });

self.onmessage = async ({ data }: MessageEvent<ToWorker>) => {
  if (data.type === "abort") return void jobs.get(data.id)?.abort();
  if (data.type === "unload") { engine?.unload(); engine = null; return; }
  const { id } = data;
  const controller = new AbortController();
  jobs.set(id, controller);
  try {
    if (data.type === "load") {
      if (engine) throw new Error("Pulse worker already has a model loaded");
      const { options, kernels } = data;
      engine = await withKernels(kernels, (kernelsUrl) => pulse.load({
        ...options, kernelsUrl, signal: controller.signal,
        onProgress: (value) => send({ id, type: "progress", value }),
      }));
      engine.lost.then((error) => send({ type: "lost", error: failure(error) }));
      send({ id, type: "result", value: engine.info() });
    } else if (data.type === "generate") {
      const value = await engine!.generate({
        ...data.options, constrain, signal: controller.signal,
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
