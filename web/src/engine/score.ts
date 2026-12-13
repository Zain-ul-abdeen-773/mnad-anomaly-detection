// Per-frame scoring around the ONNX graph, mirroring scripts/run_on_video.py:
// frames in [-1, 1], PSNR of the prediction (peak 1 after mapping to [0, 1]), the mean of the
// 32 x 32 memory distance map, the calibrated fused score and the causal EMA.
// Pure functions: used by the worker, the page and the tests.

export const SIZE = 256;
export const PLANE = SIZE * SIZE;

export interface Calibration { psnr_low: number; psnr_high: number; distance_low: number; distance_high: number; lambda: number }

/** RGBA bytes of a 256 x 256 image -> CHW float32 in [-1, 1], as load_frame produces. */
export function toTensor(rgba: Uint8ClampedArray | Uint8Array): Float32Array {
  const out = new Float32Array(3 * PLANE);
  for (let i = 0; i < PLANE; i++) {
    out[i] = rgba[4 * i] / 127.5 - 1;
    out[PLANE + i] = rgba[4 * i + 1] / 127.5 - 1;
    out[2 * PLANE + i] = rgba[4 * i + 2] / 127.5 - 1;
  }
  return out;
}

/** Concatenate the past frames along the channel axis: (1, 3 * n, 256, 256). */
export function stack(frames: Float32Array[]): Float32Array {
  const out = new Float32Array(frames.length * 3 * PLANE);
  frames.forEach((f, i) => out.set(f, i * 3 * PLANE));
  return out;
}

/** PSNR between prediction and target, both CHW in [-1, 1]. */
export function psnr(prediction: Float32Array, target: Float32Array): number {
  let sum = 0;
  for (let i = 0; i < target.length; i++) {
    const d = (prediction[i] - target[i]) / 2;
    sum += d * d;
  }
  return 10 * Math.log10(1 / (sum / target.length + 1e-10));
}

export function mean(values: ArrayLike<number>): number {
  let sum = 0;
  for (let i = 0; i < values.length; i++) sum += values[i];
  return sum / values.length;
}

const scale = (v: number, lo: number, hi: number) => (hi > lo ? Math.min(1, Math.max(0, (v - lo) / (hi - lo))) : 0);

/** S = lambda (1 - g(PSNR)) + (1 - lambda) g(D), g = min-max over normal calibration video. */
export function fused(p: number, d: number, c: Calibration): number {
  return c.lambda * (1 - scale(p, c.psnr_low, c.psnr_high)) + (1 - c.lambda) * scale(d, c.distance_low, c.distance_high);
}

/** Squared prediction error averaged over channels and pooled to a grid x grid map (for the heat overlay and box). */
export function errorGrid(prediction: Float32Array, target: Float32Array, grid = 32): Float32Array {
  const cell = SIZE / grid;
  const out = new Float32Array(grid * grid);
  for (let y = 0; y < SIZE; y++) {
    const row = Math.floor(y / cell) * grid;
    for (let x = 0; x < SIZE; x++) {
      const i = y * SIZE + x;
      let e = 0;
      for (let ch = 0; ch < 3; ch++) {
        const d = (prediction[ch * PLANE + i] - target[ch * PLANE + i]) / 2;
        e += d * d;
      }
      out[row + Math.floor(x / cell)] += e / 3;
    }
  }
  for (let i = 0; i < out.length; i++) out[i] /= cell * cell;
  return out;
}

/** Bounding box (in 256-pixel units) of the grid cells within 50 % of the peak error around the peak. */
export function errorBox(grid: Float32Array, size = 32): [number, number, number, number] {
  let peak = 0;
  for (let i = 1; i < grid.length; i++) if (grid[i] > grid[peak]) peak = i;
  const cut = grid[peak] * 0.5;
  const seen = new Uint8Array(grid.length);
  const queue = [peak];
  seen[peak] = 1;
  let x0 = size, y0 = size, x1 = 0, y1 = 0;
  while (queue.length) {
    const i = queue.pop()!;
    const x = i % size, y = Math.floor(i / size);
    x0 = Math.min(x0, x); y0 = Math.min(y0, y); x1 = Math.max(x1, x); y1 = Math.max(y1, y);
    for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
      const nx = x + dx, ny = y + dy;
      if (nx < 0 || ny < 0 || nx >= size || ny >= size) continue;
      const j = ny * size + nx;
      if (!seen[j] && grid[j] >= cut) { seen[j] = 1; queue.push(j); }
    }
  }
  const unit = SIZE / size;
  return [x0 * unit, y0 * unit, (x1 + 1) * unit, (y1 + 1) * unit];
}
