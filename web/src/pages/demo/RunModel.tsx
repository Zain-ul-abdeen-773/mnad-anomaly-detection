import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ScoreChart, type AlertSpan } from "../../components/ScoreChart";
import { Seg } from "../../components/ui";
import { Engine, hasWebGPU, type Backend } from "../../engine/engine";
import { openVideo, sampleFrames, videoFrames } from "../../engine/frames";
import { errorBox, fused, SIZE, stack, toTensor } from "../../engine/score";
import { useSample, useWeb } from "../../lib/data";
import { ONNX } from "../../lib/links";
import { P } from "../../lib/pipeline";
import type { DatasetKey } from "../../lib/types";
import { ServerRun } from "./ServerRun";

type Source = "sample" | "upload";
type Phase = { kind: "idle" } | { kind: "loading"; loaded: number; total: number | null; cached: boolean }
  | { kind: "running" } | { kind: "done" } | { kind: "stopped" } | { kind: "error"; message: string };

interface Run {
  frames: number;              // planned length of the time axis
  scores: (number | null)[];   // causal EMA score per frame
  raw: (number | null)[];
  truth?: number[];
  fps: number;
  backend: Backend | null;
  ms: number[];                // inference time per scored frame
  maxDiff: number | null;      // against the Python reference (sample clips only)
}

const LIMITS = [30, 60, 90, 150];

export default function RunModel() {
  const web = useWeb();
  const [engineKind, setEngineKind] = useState<"browser" | "server">("browser");
  const [gpu, setGpu] = useState<boolean | null>(null);
  useEffect(() => { let live = true; hasWebGPU().then((v) => { if (live) setGpu(v); }); return () => { live = false; }; }, []);
  // With WebGPU a whole 150-frame upload takes seconds; on WebAssembly a frame takes seconds, so start shorter.
  useEffect(() => { if (gpu !== null) setLimit(gpu ? 150 : 60); }, [gpu]);
  const [dataset, setDataset] = useState<DatasetKey>("ped2");
  const [source, setSource] = useState<Source>("sample");
  const [file, setFile] = useState<File | null>(null);
  const [limit, setLimit] = useState(60);
  const [percentile, setPercentile] = useState("99.5");
  const [persistence, setPersistence] = useState(0.5);
  const [phase, setPhase] = useState<Phase>({ kind: "idle" });
  const [run, setRun] = useState<Run | null>(null);
  const [cursor, setCursor] = useState<number | null>(null);
  const sample = useSample(dataset);
  const engineRef = useRef<Engine | null>(null);
  const engineFor = useRef<DatasetKey | null>(null);
  const abort = useRef<AbortController | null>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const frameStore = useRef<{ image: ImageData; grid: Float32Array | null }[]>([]);

  const calibration = sample.value?.calibration;
  const threshold = calibration?.percentiles[percentile] ?? 0;
  const fps = web.datasets[dataset].fps;

  const alerts: AlertSpan[] = useMemo(() => {
    if (!run) return [];
    const k = P.framesFor(persistence, run.fps);
    const firstScored = run.scores.findIndex((s) => s !== null);
    if (firstScored < 0) return [];
    const scored = run.scores.slice(firstScored).filter((s): s is number => s !== null);
    return P.persistenceAlerts(scored, threshold, k).map(([a, b, c]) => [a + firstScored, b + firstScored, c + firstScored]);
  }, [run, threshold, persistence]);

  const draw = useCallback((index: number) => {
    const ctx = canvas.current?.getContext("2d");
    const entry = frameStore.current[index];
    if (!ctx || !entry) return;
    ctx.putImageData(entry.image, 0, 0);
    const active = alerts.find(([, b, e]) => b <= index && index <= e);
    if (entry.grid && active) {
      const [x0, y0, x1, y1] = errorBox(entry.grid);
      ctx.strokeStyle = "#ef4444"; ctx.lineWidth = 3;
      ctx.strokeRect(x0 + 1.5, y0 + 1.5, x1 - x0 - 3, y1 - y0 - 3);
    }
  }, [alerts]);
  useEffect(() => { if (cursor !== null) draw(cursor); }, [cursor, draw]);

  // The test clip of the chosen model runs by itself when the page opens, so the demo starts without a click.
  const autoRan = useRef<DatasetKey | null>(null);
  useEffect(() => () => {
    abort.current?.abort(); engineRef.current?.dispose(); engineRef.current = null; engineFor.current = null;
    autoRan.current = null;   // StrictMode unmounts once in development; the remount must start again
  }, []);
  useEffect(() => {
    if (engineKind !== "browser" || source !== "sample" || !sample.value || sample.value.dataset !== dataset) return;
    if (autoRan.current === dataset) return;
    autoRan.current = dataset;
    void start();
    // start reads the same state this effect depends on
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [engineKind, source, sample.value, dataset]);
  useEffect(() => { setPercentile(calibration ? Object.keys(calibration.percentiles).includes("99.5") ? "99.5" : Object.keys(calibration.percentiles)[0] : "99.5"); }, [calibration]);

  const stop = () => { abort.current?.abort(); };

  const start = async () => {
    if (!sample.value) return;
    abort.current?.abort();
    const controller = new AbortController();
    abort.current = controller;
    frameStore.current = [];
    setCursor(null);
    const cal = sample.value.calibration;
    try {
      if (!engineRef.current || engineRef.current.backend === null || engineFor.current !== dataset) {
        engineRef.current?.dispose();
        const engine = new Engine();
        engineRef.current = engine;
        engineFor.current = dataset;
        setPhase({ kind: "loading", loaded: 0, total: null, cached: false });
        await engine.load(ONNX[dataset], "auto", (p) => setPhase({ kind: "loading", ...p }));
      }
      const engine = engineRef.current;
      if (controller.signal.aborted) return;

      let frames: AsyncIterable<ImageData> | ImageData[];
      let total: number, truth: number[] | undefined, close = () => {};
      if (source === "sample") {
        frames = await sampleFrames(sample.value, controller.signal);
        total = frames.length;
        truth = sample.value.labels;
      } else {
        if (!file) throw new Error("Choose a video file first.");
        const opened = await openVideo(file);
        close = opened.close;
        total = Math.min(limit, Math.round(opened.info.duration * fps));
        frames = videoFrames(opened.video, fps, 0, total, controller.signal);
      }
      const state: Run = { frames: total, scores: Array(total).fill(null), raw: Array(total).fill(null), truth, fps,
        backend: engine.backend, ms: [], maxDiff: null };
      setRun({ ...state });
      setPhase({ kind: "running" });

      const history: Float32Array[] = [];
      let previous: number | null = null, index = 0, maxDiff = 0;
      const reference = source === "sample" ? new Map(sample.value.reference.map((r) => [r.frame, r.score])) : null;
      for await (const image of frames as AsyncIterable<ImageData>) {
        if (controller.signal.aborted) break;
        const tensor = toTensor(image.data);
        frameStore.current[index] = { image, grid: null };
        if (history.length < sample.value.window) {
          history.push(tensor);
        } else {
          const result = await engine.score(stack(history), tensor);
          history.shift(); history.push(tensor);
          const raw = fused(result.psnr, result.dist, cal);
          previous = previous === null ? raw : sample.value.ema * raw + (1 - sample.value.ema) * previous;
          state.scores[index] = previous; state.raw[index] = raw; state.ms.push(result.ms);
          frameStore.current[index].grid = result.grid;
          const expected = reference?.get(index);
          if (expected !== undefined) maxDiff = Math.max(maxDiff, Math.abs(expected - previous));
        }
        state.maxDiff = reference ? maxDiff : null;
        setRun({ ...state, scores: [...state.scores] });
        setCursor(index);
        index += 1;
      }
      close();
      setPhase(controller.signal.aborted ? { kind: "stopped" } : { kind: "done" });
    } catch (e) {
      if (controller.signal.aborted) { setPhase({ kind: "stopped" }); return; }
      setPhase({ kind: "error", message: e instanceof Error ? e.message : String(e) });
    }
  };

  const busy = phase.kind === "loading" || phase.kind === "running";
  const scoredCount = run?.ms.length ?? 0;
  const avgMs = scoredCount ? run!.ms.reduce((a, b) => a + b, 0) / scoredCount : 0;
  const remaining = run && avgMs ? Math.max(0, (run.frames - (cursor ?? 0) - 1) * avgMs / 1000) : null;
  const current = cursor !== null && run ? run.scores[cursor] : null;
  const alertNow = cursor !== null && alerts.some(([, b, e]) => b <= cursor && cursor <= e);

  return (
    <div className="row g-4">
      <div className="col-lg-4">
        <div className="card"><div className="card-body d-grid gap-4">
          <div>
            <div className="small-caps mb-2">Where the model runs</div>
            <Seg label="Engine" value={engineKind} onChange={(v) => { stop(); setEngineKind(v); }}
              options={[{ value: "browser", label: "In this browser" }, { value: "server", label: "Scoring server" }]} />
            <p className="text-secondary small mt-2 mb-0">
              {engineKind === "browser"
                ? <>The exported model (63 MB, downloaded once) runs on this device with {gpu === null ? "WebGPU or WebAssembly" : gpu ? "WebGPU" : "WebAssembly (no WebGPU here, so expect a few seconds a frame)"}. Nothing is uploaded.</>
                : <>Sends the clip to the FastAPI service, which runs the PyTorch model and returns scores, alert boxes and an annotated video.</>}
            </p>
          </div>

          {engineKind === "browser" ? (
            <>
              <div>
                <div className="small-caps mb-2">Model</div>
                <Seg label="Model" value={dataset} onChange={(v) => { if (v === dataset) return; stop(); setDataset(v); setRun(null); setPhase({ kind: "idle" }); }}
                  options={[{ value: "ped2", label: "UCSD Ped2" }, { value: "avenue", label: "CUHK Avenue" }]} />
              </div>
              <div className="d-grid gap-2">
                <div className="small-caps">Footage</div>
                <label className="option">
                  <input type="radio" name="source" checked={source === "sample"} onChange={() => setSource("sample")} />
                  <span><span className="t d-block">Test clip</span>
                    <span className="d d-block">{sample.value ? <>{web.datasets[dataset].label} test video {sample.value.video}, {sample.value.frames} frames. {sample.value.why}</> : "Loading…"}</span></span>
                </label>
                <label className="option">
                  <input type="radio" name="source" checked={source === "upload"} onChange={() => setSource("upload")} />
                  <span className="flex-grow-1"><span className="t d-block">Your own video</span>
                    <span className="d d-block mb-2">Any clip the browser can play. Each model only knows its own camera, so other scenes mostly score as unusual. Compression matters too: the normal range of the score is narrow, and a heavily compressed copy of even a test video can score as unusual throughout.</span>
                    {source === "upload" && (
                      <>
                        <input className="form-control form-control-sm" type="file" accept="video/*" onChange={(e) => setFile(e.target.files?.[0] ?? null)} />
                        <div className="mt-2">
                          <span className="small text-secondary d-block mb-1">Frames to score (at {fps} fps)</span>
                          <Seg label="Frames" value={limit} onChange={setLimit} options={LIMITS.map((n) => ({ value: n, label: String(n) }))} />
                        </div>
                      </>
                    )}
                  </span>
                </label>
              </div>
              <div className="d-flex gap-2">
                {busy
                  ? <button type="button" className="btn btn-outline-secondary flex-grow-1" onClick={stop}>Stop</button>
                  : <button type="button" className="btn btn-primary flex-grow-1" disabled={!sample.value || (source === "upload" && !file)} onClick={start}>
                      {run ? "Run again" : "Run the model"}</button>}
              </div>
              {sample.error && <p className="text-danger small m-0">{sample.error}</p>}
            </>
          ) : <ServerRun dataset={dataset} />}
        </div></div>
      </div>

      {engineKind === "server" && <div className="col-lg-8" id="server-result" />}
      {engineKind === "browser" && (
        <div className="col-lg-8">
          <div className="card"><div className="card-body">
            <div className="row g-4">
              <div className="col-md-5">
                <div className="viewer">
                  <canvas ref={canvas} width={SIZE} height={SIZE} aria-label="Current frame" />
                  {!run && <div className="empty">The frame being scored appears here.</div>}
                  {run && <span className={`state ${alertNow ? "on" : ""}`}>{alertNow ? "ALERT" : current === null ? "WARMING UP" : "NORMAL"}</span>}
                </div>
              </div>
              <div className="col-md-7">
                <Status phase={phase} run={run} cursor={cursor} avgMs={avgMs} remaining={remaining} />
                <dl className="kv mt-3">
                  <dt>Score now</dt><dd>{current === null || current === undefined ? "–" : current.toFixed(3)}</dd>
                  <dt>Threshold</dt><dd>{threshold.toFixed(3)} (P{Number(percentile)} of normal video)</dd>
                  <dt>Alerts</dt><dd>{alerts.length}</dd>
                  {run?.truth && cursor !== null && <><dt>Ground truth</dt><dd>{run.truth[cursor] ? "abnormal" : "normal"}</dd></>}
                  {run?.maxDiff !== null && run?.maxDiff !== undefined && scoredCount > 0 && (
                    <><dt>Python reference</dt><dd title="Largest difference from the score computed in Python with ONNX Runtime on the same pixels">
                      {run.maxDiff < 1e-3 ? `matches (max diff ${run.maxDiff.toExponential(1)})` : `differs by up to ${run.maxDiff.toFixed(4)}`}</dd></>
                  )}
                </dl>
              </div>
            </div>
            <div className="mt-4">
              <div className="d-flex flex-wrap gap-3 justify-content-between align-items-center mb-2">
                <div className="small-caps">Anomaly score over time</div>
                <div className="d-flex flex-wrap gap-2">
                  {calibration && <Seg label="Threshold" value={percentile} onChange={setPercentile}
                    options={["99.0", "99.5", "99.9"].filter((p) => p in calibration.percentiles).map((p) => ({ value: p, label: `P${Number(p)}` }))} />}
                  <Seg label="Persistence" value={persistence} onChange={setPersistence}
                    options={[0.3, 0.5, 1].map((s) => ({ value: s, label: `${s} s` }))} />
                </div>
              </div>
              <ScoreChart label="Anomaly score of each frame with the alert threshold" scores={run?.scores ?? []}
                frames={run?.frames ?? 60} threshold={threshold} alerts={alerts} truth={run?.truth} cursor={cursor}
                fps={run?.fps ?? fps} onSeek={phase.kind === "running" ? undefined : setCursor} />
              <p className="small text-secondary mt-2 mb-0">
                Dashed line: the alert threshold. An alert is raised when the score stays above it for {persistence} s and
                ends when it falls below 80 % of it.{run?.truth ? " Grey bar: frames the dataset labels abnormal." : ""}
                {phase.kind === "done" ? " Click the chart to step through the frames." : ""}
              </p>
            </div>
          </div></div>
        </div>
      )}
    </div>
  );
}

function Status({ phase, run, cursor, avgMs, remaining }:
  { phase: Phase; run: Run | null; cursor: number | null; avgMs: number; remaining: number | null }) {
  if (phase.kind === "idle" || (!run && phase.kind !== "loading" && phase.kind !== "error"))
    return <p className="text-secondary m-0">Choose the footage and press <b>Run the model</b>.</p>;
  if (phase.kind === "error") return <div className="text-danger" role="alert">{phase.message}</div>;
  if (phase.kind === "loading") {
    const pct = phase.total ? (100 * phase.loaded) / phase.total : null;
    return (
      <div>
        <div className="d-flex justify-content-between small mb-1">
          <span>{phase.cached ? "Loading the model from this browser's cache" : "Downloading the model"}</span>
          <span className="num">{(phase.loaded / 1e6).toFixed(0)}{phase.total ? ` / ${(phase.total / 1e6).toFixed(0)}` : ""} MB</span>
        </div>
        <div className="progress"><div className="progress-bar" style={{ width: `${pct ?? 5}%` }} /></div>
      </div>
    );
  }
  const done = cursor === null ? 0 : cursor + 1;
  const pct = run ? (100 * done) / run.frames : 0;
  return (
    <div>
      <div className="d-flex flex-wrap justify-content-between column-gap-3 small mb-1">
        <span className="text-nowrap">{phase.kind === "running" ? "Scoring" : phase.kind === "stopped" ? "Stopped" : "Finished"} · frame {done} of {run?.frames}</span>
        <span className="num text-nowrap">{run?.backend === "webgpu" ? "WebGPU" : "WebAssembly"}{avgMs ? ` · ${(avgMs / 1000).toFixed(2)} s/frame` : ""}</span>
      </div>
      <div className="progress"><div className="progress-bar" style={{ width: `${pct}%` }} /></div>
      {phase.kind === "running" && remaining !== null && remaining > 5 && (
        <div className="small text-secondary mt-1">About {remaining > 90 ? `${Math.round(remaining / 60)} min` : `${Math.round(remaining)} s`} left</div>
      )}
    </div>
  );
}
