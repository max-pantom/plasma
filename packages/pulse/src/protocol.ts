// The messages between Pulse.load(name, { worker: true }) and worker.ts. Private to this package.
import type { Engine, EngineGenerateOptions, EngineInfo, EngineLoadOptions, EngineResult } from "../../../pulse-wasm/js/pulse.ts";

export type Backend = Pick<Engine, "lost" | "info" | "generate" | "unload">;
export type EngineProgress = { stage: string; loaded: number; total: number };
export type WorkerError = { name: string; message: string };

export type ToWorker =
  | { id: number; type: "load"; kernels: string | URL | null; options: Omit<EngineLoadOptions, "signal" | "onProgress" | "kernelsUrl"> }
  | { id: number; type: "generate"; options: EngineGenerateOptions }
  | { id: number; type: "abort" }
  | { type: "unload" };

export type FromWorker =
  | { id: number; type: "progress"; value: EngineProgress }
  | { id: number; type: "token"; value: { id: number; text: string } }
  | { id: number; type: "result"; value: EngineInfo | EngineResult }
  | { id: number; type: "error"; error: WorkerError }
  | { type: "info"; value: EngineInfo }
  | { type: "lost"; error: WorkerError };
