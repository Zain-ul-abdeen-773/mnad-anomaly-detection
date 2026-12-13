// Client for the scoring API (serve/app.py). The base URL comes from VITE_API_URL at build time
// and can be changed in the page (kept in localStorage), so the same build can point at a
// Hugging Face Space, Render, or a local `uvicorn serve.app:app`.

const KEY = "mnad.api";
export const DEFAULT_API = (import.meta.env.VITE_API_URL as string | undefined)?.replace(/\/$/, "") ?? "";

export function apiBase(): string {
  try {
    return (localStorage.getItem(KEY) ?? DEFAULT_API).replace(/\/$/, "");
  } catch {
    return DEFAULT_API;
  }
}

export function setApiBase(url: string): void {
  try {
    if (url.trim()) localStorage.setItem(KEY, url.trim());
    else localStorage.removeItem(KEY);
  } catch {
    /* private mode: keep the build default */
  }
}

export interface Health { status: "ok" | "degraded"; models: string[]; queue: number; device: string; error: string | null }

export interface ApiAlert { alert_id: number; start_frame: number; raised_at_frame: number; end_frame: number;
  peak_frame: number; score: number; box: number[]; confident: boolean; crop_url: string }

export interface JobResult {
  model: { name: string; version: string; dataset: string; frame_auc: number };
  threshold: number; persistence_frames: number; fps_source: number; fps_processing: number; frames: number;
  truncated: boolean; frame_offset: number; scores: number[]; alerts: ApiAlert[];
  video_url: string; curve_url: string; alerts_url: string; video_h264: boolean;
}

export interface JobStatus {
  job: string; status: "queued" | "running" | "done" | "error"; stage: string; done: number; total: number | null;
  queued_ahead: number; result?: JobResult; error?: string; code?: number;
}

async function json<T>(response: Response): Promise<T> {
  if (!response.ok) {
    let detail = `${response.status} ${response.statusText}`;
    try {
      const body = await response.json();
      if (body?.detail) detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch { /* not JSON */ }
    throw new Error(detail);
  }
  return response.json() as Promise<T>;
}

export async function health(base = apiBase(), signal?: AbortSignal): Promise<Health> {
  if (!base) throw new Error("no API address configured");
  return json<Health>(await fetch(`${base}/health`, { signal }));
}

export async function submit(file: Blob, name: string, model: string, percentile: number, persistence: number,
                             base = apiBase()): Promise<string> {
  const form = new FormData();
  form.append("file", file, name);
  form.append("model", model);
  form.append("percentile", String(percentile));
  form.append("persistence", String(persistence));
  const reply = await json<{ job: string }>(await fetch(`${base}/api/score`, { method: "POST", body: form }));
  return reply.job;
}

export async function status(job: string, base = apiBase()): Promise<JobStatus> {
  return json<JobStatus>(await fetch(`${base}/api/jobs/${job}`));
}

export const absolute = (path: string, base = apiBase()) => (path.startsWith("http") ? path : `${base}${path}`);
