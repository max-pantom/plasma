// The engine answers one request at a time. This is the queue for one loaded model. Private to this package.
import type { GenerateOptions, Message, PulseModel, Stream } from "./types.ts";

export interface SharedModel {
  /** From now on stream() and generate() on this model wait their turn instead of throwing. The store calls this. */
  share(): void;
  /** stream(), waiting its turn whether or not the model is shared. */
  wait(messages: Message[], options: GenerateOptions): Stream;
}

export const sharedModels = new WeakMap<PulseModel, SharedModel>();

const lines = new WeakMap<object, { last: Promise<void>; length: number }>();

/** How many requests for this model are running or waiting. */
export const lineLength = (model: object) => lines.get(model)?.length ?? 0;

/** Takes a place in the model's queue. Wait for `ahead` if `mustWait`, and always call leave() when done. */
export function joinLine(model: object) {
  const line = lines.get(model) ?? { last: Promise.resolve(), length: 0 };
  lines.set(model, line);
  const ahead = line.last, mustWait = line.length > 0;
  let open!: () => void, left = false;
  line.last = new Promise<void>((resolve) => { open = resolve; });
  line.length++;
  return {
    ahead,
    mustWait,
    leave() {
      if (left) return;
      left = true;
      line.length--;
      void ahead.then(open); // someone who gave up waiting must not let the next one pass the one still running
    },
  };
}

/** The promise, unless the signal fires first. The work behind the promise carries on. */
export function unlessAborted<T>(promise: Promise<T>, signal: AbortSignal | undefined): Promise<T> {
  if (!signal) return promise;
  return new Promise<T>((resolve, reject) => {
    const abort = () => reject(signal.reason);
    if (signal.aborted) abort();
    else signal.addEventListener("abort", abort, { once: true });
    promise.then(resolve, reject).finally(() => signal.removeEventListener("abort", abort));
  });
}
