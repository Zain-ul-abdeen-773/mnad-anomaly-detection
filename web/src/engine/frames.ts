// Frame sources for the in-browser engine. Both yield 256 x 256 RGBA frames.
//  - sample sprites: lossless PNGs of frames already resized by OpenCV, so the pixels are
//    exactly those the Python reference saw;
//  - an uploaded video: decoded by the browser and resized on a canvas, which is close to,
//    but not bit-identical with, OpenCV's bilinear resize.
import type { Sample } from "../lib/types";
import { SIZE } from "./score";

function canvas(width: number, height: number) {
  const c = document.createElement("canvas");
  c.width = width; c.height = height;
  const ctx = c.getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new Error("this browser cannot read canvas pixels");
  return { c, ctx };
}

export async function sampleFrames(sample: Sample, signal?: AbortSignal): Promise<ImageData[]> {
  const frames: ImageData[] = [];
  for (const sprite of sample.sprites) {
    const response = await fetch(sprite.file, { signal });
    if (!response.ok) throw new Error(`${sprite.file}: ${response.status}`);
    const bitmap = await createImageBitmap(await response.blob(), { colorSpaceConversion: "none", premultiplyAlpha: "none" });
    const { ctx } = canvas(bitmap.width, bitmap.height);
    ctx.drawImage(bitmap, 0, 0);
    for (let i = 0; i < sprite.frames; i++) {
      const x = (i % sample.per_row) * SIZE, y = Math.floor(i / sample.per_row) * SIZE;
      frames.push(ctx.getImageData(x, y, SIZE, SIZE));
    }
    bitmap.close();
  }
  return frames;
}

export interface VideoInfo { duration: number; width: number; height: number }

/** Open a local video file; resolves once its size and duration are known. */
export async function openVideo(file: File): Promise<{ video: HTMLVideoElement; info: VideoInfo; close: () => void }> {
  const url = URL.createObjectURL(file);
  const video = document.createElement("video");
  video.muted = true; video.playsInline = true; video.preload = "auto"; video.src = url;
  await new Promise<void>((resolve, reject) => {
    video.onloadeddata = () => resolve();
    video.onerror = () => reject(new Error("this browser cannot decode the file; try an MP4 (H.264) or WebM clip"));
  });
  // iOS only decodes after a play request
  await video.play().catch(() => undefined);
  video.pause();
  return {
    video, info: { duration: video.duration, width: video.videoWidth, height: video.videoHeight },
    close: () => { video.removeAttribute("src"); video.load(); URL.revokeObjectURL(url); },
  };
}

/** Grab frames at a fixed rate by seeking, which works the same in every browser. Each seek aims at the middle
 *  of a frame's display time: aimed at its first instant, a seek often lands on the frame before, and the
 *  repeated frame then looks like a jolt of motion to the model. */
export async function* videoFrames(video: HTMLVideoElement, fps: number, start: number, count: number,
                                   signal?: AbortSignal): AsyncGenerator<ImageData> {
  const { ctx } = canvas(SIZE, SIZE);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "low";   // bilinear, as OpenCV's INTER_LINEAR in the Python pipeline
  for (let i = 0; i < count; i++) {
    if (signal?.aborted) return;
    const t = start + (i + 0.5) / fps;
    if (t > video.duration) return;
    await new Promise<void>((resolve) => {
      const done = () => { video.removeEventListener("seeked", done); resolve(); };
      video.addEventListener("seeked", done);
      video.currentTime = t;
    });
    ctx.drawImage(video, 0, 0, SIZE, SIZE);
    yield ctx.getImageData(0, 0, SIZE, SIZE);
  }
}
