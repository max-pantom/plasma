// @primitive8/pulse/react: one hook, usePulse. React is an optional peer dependency.
import { useCallback, useEffect, useRef, useState } from "react";
import { Pulse } from "./index.js";

const IDLE = { status: "idle", progress: null, error: null, ai: null };

export function usePulse(model = Pulse.DEFAULT_MODEL, options = {}) {
  const { autoLoad = false, ...loadOptions } = options;
  const [state, setState] = useState(IDLE);
  const latest = useRef({ model, loadOptions });
  latest.current = { model, loadOptions };
  const run = useRef(null); // { controller, ai }

  const dispose = useCallback(() => {
    const current = run.current;
    run.current = null;
    current?.controller.abort();
    current?.ai?.dispose();
    setState((s) => (s.status === "unsupported" ? s : IDLE));
  }, []);

  const load = useCallback(async () => {
    if (run.current) return;
    if (!Pulse.supported()) { setState({ ...IDLE, status: "unsupported" }); return; }
    const current = { controller: new AbortController(), ai: null };
    run.current = current;
    const live = () => run.current === current;
    setState({ status: "loading", progress: null, error: null, ai: null });
    try {
      const { model, loadOptions } = latest.current;
      const ai = await Pulse.load(model, {
        ...loadOptions,
        signal: current.controller.signal,
        onProgress: (progress) => { if (live()) setState((s) => ({ ...s, progress })); loadOptions.onProgress?.(progress); },
      });
      if (!live()) { ai.dispose(); return; }
      current.ai = ai;
      ai.lost.then((error) => { if (live()) setState((s) => ({ ...s, status: "error", error })); });
      setState({ status: "ready", progress: null, error: null, ai });
    } catch (error) {
      if (!live()) return;
      run.current = null;
      if (error?.name === "AbortError") setState(IDLE);
      else setState({ status: "error", progress: null, error, ai: null });
    }
  }, []);

  useEffect(() => {
    if (!Pulse.supported()) setState({ ...IDLE, status: "unsupported" });
    else if (autoLoad) load();
    return dispose;
  }, [model, autoLoad, load, dispose]);

  return { ...state, load, dispose };
}
