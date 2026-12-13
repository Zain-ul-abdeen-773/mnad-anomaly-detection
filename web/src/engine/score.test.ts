// The in-browser engine against the Python reference written by scripts/build_web_samples.py.
import { existsSync, readFileSync } from "node:fs";
import { PNG } from "pngjs";
import { describe, expect, it } from "vitest";
import type { Sample } from "../lib/types";
import { errorBox, fused, psnr, SIZE, stack, toTensor } from "./score";

const root = new URL("../../public/", import.meta.url);
const sample = (dataset: string): Sample => JSON.parse(readFileSync(new URL(`samples/${dataset}/sample.json`, root), "utf8"));

/** RGBA pixels of every frame in a sample, decoded from the lossless sprites. */
function frames(s: Sample): Uint8Array[] {
  const out: Uint8Array[] = [];
  for (const sprite of s.sprites) {
    const png = PNG.sync.read(readFileSync(new URL(sprite.file, root)));
    for (let i = 0; i < sprite.frames; i++) {
      const x0 = (i % s.per_row) * SIZE, y0 = Math.floor(i / s.per_row) * SIZE;
      const rgba = new Uint8Array(SIZE * SIZE * 4);
      for (let y = 0; y < SIZE; y++) {
        const from = ((y0 + y) * png.width + x0) * 4;
        rgba.set(png.data.subarray(from, from + SIZE * 4), y * SIZE * 4);
      }
      out.push(rgba);
    }
  }
  return out;
}

describe.each(["ped2", "avenue"])("%s sample", (dataset) => {
  const s = sample(dataset);

  it("has one label and one sprite cell per frame", () => {
    expect(s.labels).toHaveLength(s.frames);
    expect(s.sprites.reduce((n, x) => n + x.frames, 0)).toBe(s.frames);
    expect(s.reference).toHaveLength(s.frames - s.window);
  });

  it("fuses and smooths exactly as the Python reference", () => {
    let previous: number | null = null;
    for (const r of s.reference) {
      const raw = fused(r.psnr, r.dist, s.calibration);
      previous = previous === null ? raw : s.ema * raw + (1 - s.ema) * previous;
      expect(raw).toBeCloseTo(r.raw, 5);
      expect(previous).toBeCloseTo(r.score, 5);
    }
  });

  it("decodes the sprites into the model's input range", () => {
    const first = toTensor(frames(s)[0]);
    expect(first).toHaveLength(3 * SIZE * SIZE);
    expect(Math.min(...first.slice(0, 5000))).toBeGreaterThanOrEqual(-1);
    expect(Math.max(...first.slice(0, 5000))).toBeLessThanOrEqual(1);
  });
});

describe("score helpers", () => {
  it("gives a PSNR of 100 dB for a perfect prediction (the 1e-10 floor)", () => {
    const a = new Float32Array(12).fill(0.25);
    expect(psnr(a, a)).toBeCloseTo(100, 6);
  });

  it("boxes the region around the largest error", () => {
    const grid = new Float32Array(32 * 32);
    for (const [x, y] of [[10, 5], [11, 5], [10, 6]]) grid[y * 32 + x] = 1;
    grid[30 * 32 + 30] = 0.2;
    expect(errorBox(grid)).toEqual([80, 40, 96, 56]);
  });
});

// Runs the real ONNX graph with ONNX Runtime (WebAssembly) when the model file is present:
// `python -m scripts.fetch_web_models` puts it there, and the Pages workflow does so before testing.
const model = new URL("models/ped2_pred_mem_e20.onnx", root);
describe.skipIf(!existsSync(model))("ONNX Runtime Web on the Ped2 sample", () => {
  it("reproduces the first Python reference scores", async () => {
    const ort = await import("onnxruntime-web");
    ort.env.wasm.numThreads = 1;
    const session = await ort.InferenceSession.create(readFileSync(model), { executionProviders: ["wasm"] });
    const s = sample("ped2");
    const tensors = frames(s).slice(0, s.window + 3).map(toTensor);
    for (let t = s.window; t < tensors.length; t++) {
      const x = new ort.Tensor("float32", stack(tensors.slice(t - s.window, t)), [1, 3 * s.window, SIZE, SIZE]);
      const result = await session.run({ x });
      const p = psnr(result.out.data as Float32Array, tensors[t]);
      const d = (result.dist_map.data as Float32Array).reduce((a, b) => a + b, 0) / result.dist_map.data.length;
      const ref = s.reference[t - s.window];
      expect(Math.abs(p - ref.psnr)).toBeLessThan(1e-3);
      expect(Math.abs(fused(p, d, s.calibration) - ref.raw)).toBeLessThan(1e-4);
    }
  }, 180_000);
});
