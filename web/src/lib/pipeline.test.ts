import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { P, replay, replayAll } from "./pipeline";
import type { Stream, WebData } from "./types";

const load = <T>(name: string): T => JSON.parse(readFileSync(new URL(`../../public/data/${name}`, import.meta.url), "utf8"));
const web = load<WebData>("web.json");
const streams: Record<string, Stream> = { ped2: load("stream_ped2.json"), avenue: load("stream_avenue.json") };

describe("streaming replay", () => {
  it("reproduces every logged operating point of results/analysis/operating_curve.csv", () => {
    expect(web.streaming.operating.length).toBeGreaterThan(0);
    for (const row of web.streaming.operating) {
      const total = replayAll(streams[row.dataset], row.threshold, row.persistence);
      expect({ alerts: total.alerts, false_alarms: total.false_alarms, detected: total.events_detected, events: total.events })
        .toEqual({ alerts: row.alerts, false_alarms: row.false_alarms, detected: row.detected, events: row.events });
    }
  });

  it("places alerts inside the video, after the prediction offset", () => {
    for (const stream of Object.values(streams)) {
      for (const video of Object.keys(stream.videos)) {
        const run = replay(stream, video, stream.calibration.percentiles["99.5"], 0.5);
        expect(run.score.length).toBe(stream.videos[video].labels.length - stream.offset);
        for (const [start, raised, end] of run.alerts) {
          expect(start).toBeGreaterThanOrEqual(stream.offset);
          expect(start).toBeLessThanOrEqual(raised);
          expect(raised).toBeLessThanOrEqual(end);
          expect(end).toBeLessThan(stream.videos[video].labels.length);
        }
      }
    }
  });

  it("raises an alert only after k frames above the threshold", () => {
    const k = P.framesFor(0.5, 15);
    expect(k).toBe(8);
    const scores = [...Array(7).fill(0.9), 0.1, ...Array(8).fill(0.9), 0.1];
    expect(P.persistenceAlerts(scores, 0.5, k)).toEqual([[8, 15, 15]]);
  });
});

describe("exported data", () => {
  it("counts the test frames the ingest manifests expect", () => {
    const frames = (d: "ped2" | "avenue") => web.datasets[d].test.reduce((n, v) => n + v.frames, 0);
    expect(frames("ped2")).toBe(2010);
    expect(frames("avenue")).toBe(15324);
  });

  it("serves exactly two production models, both with a release", () => {
    const production = web.registry.models.filter((m) => m.stage === "production");
    expect(production.map((m) => m.dataset).sort()).toEqual(["avenue", "ped2"]);
    for (const m of production) expect(m.release).toMatch(/\/releases\/tag\/model-/);
  });

  it("has a lossless sample clip for the live API", () => {
    expect(web.samples.length).toBeGreaterThan(0);
    expect(web.samples[0].file).toMatch(/\.avi$/);
  });
});
