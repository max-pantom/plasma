import type { LoadOptions, LoadProgress, PulseModel } from "./index";

export interface UsePulseOptions extends Omit<LoadOptions, "signal"> {
  /** Start loading when the component mounts. Default false: call load() yourself, for example from a button. */
  autoLoad?: boolean;
}

export interface UsePulseResult {
  status: "idle" | "loading" | "ready" | "error" | "unsupported";
  progress: LoadProgress | null;
  error: Error | null;
  ai: PulseModel | null;
  load(): Promise<void>;
  /** Stops a load or frees the model. The hook does this by itself when the component unmounts. */
  dispose(): void;
}

export declare function usePulse(model?: string, options?: UsePulseOptions): UsePulseResult;
