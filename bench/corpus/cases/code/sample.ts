export interface User { id: number; name: string; email?: string }
type Handler<T> = (value: T) => void | Promise<void>;

export class Emitter<T> {
  private handlers: Handler<T>[] = [];
  on(h: Handler<T>): () => void {
    this.handlers.push(h);
    return () => { this.handlers = this.handlers.filter((x) => x !== h); };
  }
  async emit(v: T): Promise<void> {
    for (const h of this.handlers) await h(v);
  }
}

export const isUser = (x: unknown): x is User =>
  typeof x === "object" && x !== null && typeof (x as any).id === "number";
