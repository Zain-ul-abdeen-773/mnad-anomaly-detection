/// <reference lib="webworker" />
// Runs the exported MNAD graph with ONNX Runtime Web, off the page's main thread.
// WebGPU when the browser has it, otherwise WebAssembly on the CPU. The model file is kept in
// the Cache API, so a second visit does not download it again.
import * as ort from "onnxruntime-web/webgpu";
import { errorGrid, mean, psnr } from "./score";

declare const self: DedicatedWorkerGlobalScope;

export type Backend = "webgpu" | "wasm";
export type ToWorker =
  | { type: "init"; url: string; prefer: Backend | "auto" }
  | { type: "frame"; id: number; inputs: Float32Array; target: Float32Array; channels: number };
export type FromWorker =
  | { type: "progress"; loaded: number; total: number | null; cached: boolean }
  | { type: "ready"; backend: Backend; ms: number }
  | { type: "result"; id: number; psnr: number; dist: number; grid: Float32Array; ms: number }
  | { type: "error"; message: string; id?: number };

let session: ort.InferenceSession | null = null;
const post = (m: FromWorker, transfer: Transferable[] = []) => self.postMessage(m, transfer);

async function fetchModel(url: string): Promise<Uint8Array> {
  const cacheName = "mnad-models-v1";
  const cache = "caches" in self ? await caches.open(cacheName).catch(() => null) : null;
  const hit = cache ? await cache.match(url) : undefined;
  const response = hit ?? await fetch(url);
  if (!response.ok) throw new Error(`model download failed: ${response.status} ${response.statusText}`);
  const total = Number(response.headers.get("content-length")) || null;
  if (hit || !response.body) {
    const bytes = new Uint8Array(await response.arrayBuffer());
    post({ type: "progress", loaded: bytes.length, total: bytes.length, cached: Boolean(hit) });
    return bytes;
  }
  const reader = response.body.getReader();
  const parts: Uint8Array[] = [];
  let loaded = 0, last = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    loaded += value.length;
    if (loaded - last > 1 << 20) { post({ type: "progress", loaded, total, cached: false }); last = loaded; }
  }
  const bytes = new Uint8Array(loaded);
  let offset = 0;
  for (const p of parts) { bytes.set(p, offset); offset += p.length; }
  post({ type: "progress", loaded, total: total ?? loaded, cached: false });
  if (cache && bytes[0] !== 0x3c) await cache.put(url, new Response(bytes, { headers: { "content-type": "application/octet-stream" } })).catch(() => undefined);
  return bytes;
}

async function init(url: string, prefer: Backend | "auto") {
  const t0 = performance.now();
  const model = await fetchModel(url);
  if (model[0] === 0x3c) throw new Error(`no model at ${url} (the server returned a web page)`);
  ort.env.logLevel = "error";
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
  const order: Backend[] = prefer === "wasm" ? ["wasm"] : ["webgpu", "wasm"];
  const failures: string[] = [];
  for (const backend of order) {
    if (backend === "webgpu" && !("gpu" in navigator)) continue;
    try {
      // A failed attempt can leave the buffer detached, so each backend gets its own copy.
      session = await ort.InferenceSession.create(model.slice(), { executionProviders: [backend], graphOptimizationLevel: "all", logSeverityLevel: 3 });
      post({ type: "ready", backend, ms: performance.now() - t0 });
      return;
    } catch (e) {
      const text = e instanceof Error ? e.message : String(e);
      console.warn(`${backend} backend failed: ${text}`);
      failures.push(`${backend}: ${text}`);
    }
  }
  throw new Error(failures.length ? failures.join("; ") : "no execution provider available");
}

self.onmessage = async (event: MessageEvent<ToWorker>) => {
  const message = event.data;
  try {
    if (message.type === "init") {
      await init(message.url, message.prefer);
    } else if (message.type === "frame") {
      if (!session) throw new Error("model not loaded");
      const t0 = performance.now();
      const x = new ort.Tensor("float32", message.inputs, [1, message.channels, 256, 256]);
      const result = await session.run({ x });
      const out = result.out.data as Float32Array;
      const dist = mean(result.dist_map.data as Float32Array);
      const grid = errorGrid(out, message.target);
      post({ type: "result", id: message.id, psnr: psnr(out, message.target), dist, grid, ms: performance.now() - t0 }, [grid.buffer]);
    }
  } catch (e) {
    post({ type: "error", message: e instanceof Error ? e.message : String(e), id: message.type === "frame" ? message.id : undefined });
  }
};
