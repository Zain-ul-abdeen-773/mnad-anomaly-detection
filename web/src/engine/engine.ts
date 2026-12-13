// Page-side handle on the inference worker.
import type { Backend, FromWorker, ToWorker } from "./worker";

export type { Backend };
export interface FrameResult { psnr: number; dist: number; grid: Float32Array; ms: number }
export interface LoadProgress { loaded: number; total: number | null; cached: boolean }

export class Engine {
  private worker: Worker;
  private next = 0;
  private pending = new Map<number, { resolve: (r: FrameResult) => void; reject: (e: Error) => void }>();
  private onProgress: ((p: LoadProgress) => void) | null = null;
  private ready: { resolve: (b: { backend: Backend; ms: number }) => void; reject: (e: Error) => void } | null = null;
  backend: Backend | null = null;

  constructor() {
    this.worker = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
    this.worker.onmessage = (event: MessageEvent<FromWorker>) => this.receive(event.data);
    this.worker.onerror = (event) => this.failAll(new Error(event.message || "the inference worker failed to start"));
  }

  private receive(m: FromWorker) {
    if (m.type === "progress") this.onProgress?.(m);
    else if (m.type === "ready") { this.backend = m.backend; this.ready?.resolve(m); this.ready = null; }
    else if (m.type === "result") { this.pending.get(m.id)?.resolve(m); this.pending.delete(m.id); }
    else if (m.type === "error") {
      const error = new Error(m.message);
      if (m.id !== undefined) { this.pending.get(m.id)?.reject(error); this.pending.delete(m.id); }
      else { this.ready?.reject(error); this.ready = null; }
    }
  }

  private failAll(error: Error) {
    this.ready?.reject(error); this.ready = null;
    for (const p of this.pending.values()) p.reject(error);
    this.pending.clear();
  }

  load(url: string, prefer: Backend | "auto", onProgress: (p: LoadProgress) => void) {
    this.onProgress = onProgress;
    return new Promise<{ backend: Backend; ms: number }>((resolve, reject) => {
      this.ready = { resolve, reject };
      // A relative path would resolve against the worker script (assets/), not the page.
      const absolute = new URL(url, document.baseURI).href;
      this.worker.postMessage({ type: "init", url: absolute, prefer } satisfies ToWorker);
    });
  }

  score(inputs: Float32Array, target: Float32Array): Promise<FrameResult> {
    const id = this.next++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      const message: ToWorker = { type: "frame", id, inputs, target, channels: inputs.length / (256 * 256) };
      // the inputs are rebuilt for every frame, so hand them over instead of copying; the target is still needed here
      this.worker.postMessage(message, [inputs.buffer]);
    });
  }

  dispose() {
    this.failAll(new Error("stopped"));
    this.worker.terminate();
  }
}

/** True when the browser exposes WebGPU and a GPU adapter is actually available. */
export async function hasWebGPU(): Promise<boolean> {
  const gpu = typeof navigator !== "undefined" ? (navigator as Navigator & { gpu?: { requestAdapter(): Promise<unknown> } }).gpu : undefined;
  if (!gpu) return false;
  try { return Boolean(await gpu.requestAdapter()); } catch { return false; }
}
