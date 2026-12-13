// Typed access to the streaming maths in docs/assets/pipeline.js (one source for the legacy site,
// this app and the Python parity tests). The file attaches itself to globalThis.MNADPipeline.
import "@pipeline";
import type { Stream } from "./types";

type Alert = [number, number, number]; // start, raised, end (score indices)

interface PipelineApi {
  fusedScore(psnr: number, dist: number, cal: Stream["calibration"]): number;
  ema(values: number[], alpha: number): number[];
  persistenceAlerts(scores: number[], threshold: number, k: number): Alert[];
  abnormalRuns(labels: number[]): [number, number][];
  alertMetrics(alerts: Alert[], labels: number[], fps: number):
    { false_alarms: number; events: number; events_detected: number; normal_seconds: number };
  framesFor(seconds: number, fps: number): number;
}

export const P = (globalThis as unknown as { MNADPipeline: PipelineApi }).MNADPipeline;

export interface Replay {
  score: number[];        // causal EMA score per scored frame
  alerts: Alert[];        // frame indices (offset applied)
  events: [number, number][];
  metrics: ReturnType<PipelineApi["alertMetrics"]> & { alerts: number };
  latency: (number | null)[]; // seconds from event start to the first alert raised inside it
}

const cache = new WeakMap<object, number[]>();

function smoothed(stream: Stream, video: string): number[] {
  const v = stream.videos[video];
  let out = cache.get(v);
  if (!out) {
    out = P.ema(v.psnr.map((p, i) => P.fusedScore(p, v.dist[i], stream.calibration)), stream.ema_alpha);
    cache.set(v, out);
  }
  return out;
}

export function replay(stream: Stream, video: string, threshold: number, persistenceSeconds: number): Replay {
  const v = stream.videos[video];
  const score = smoothed(stream, video);
  const k = P.framesFor(persistenceSeconds, stream.fps);
  const alerts = P.persistenceAlerts(score, threshold, k)
    .map(([a, b, c]) => [a + stream.offset, b + stream.offset, c + stream.offset] as Alert);
  const metrics = P.alertMetrics(alerts, v.labels, stream.fps);
  const events = P.abnormalRuns(v.labels);
  const latency = events.map(([s, e]) => {
    const hit = alerts.find(([a0, , a2]) => a0 <= e && s <= a2);
    return hit ? (hit[1] - s) / stream.fps : null;
  });
  return { score, alerts, events, metrics: { ...metrics, alerts: alerts.length }, latency };
}

/** Totals over every test video: the numbers the logged operating curve records. */
export function replayAll(stream: Stream, threshold: number, persistenceSeconds: number) {
  const total = { alerts: 0, false_alarms: 0, events: 0, events_detected: 0, normal_seconds: 0 };
  for (const video of Object.keys(stream.videos)) {
    const { metrics } = replay(stream, video, threshold, persistenceSeconds);
    total.alerts += metrics.alerts;
    total.false_alarms += metrics.false_alarms;
    total.events += metrics.events;
    total.events_detected += metrics.events_detected;
    total.normal_seconds += metrics.normal_seconds;
  }
  return total;
}
