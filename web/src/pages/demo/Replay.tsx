import { useEffect, useMemo, useRef, useState } from "react";
import { ScoreChart } from "../../components/ScoreChart";
import { Seg } from "../../components/ui";
import { useStream, useWeb } from "../../lib/data";
import { P, replay, replayAll } from "../../lib/pipeline";
import type { DatasetKey } from "../../lib/types";

export default function Replay() {
  const web = useWeb();
  const [dataset, setDataset] = useState<DatasetKey>("ped2");
  const { value: stream, error } = useStream(dataset);
  const [video, setVideo] = useState("04");
  const [percentile, setPercentile] = useState("99.5");
  const [persistence, setPersistence] = useState(0.5);
  const [speed, setSpeed] = useState(2);
  const [playing, setPlaying] = useState(true);
  const [frame, setFrame] = useState(0);

  useEffect(() => { setVideo(dataset === "ped2" ? "04" : "06"); setFrame(0); }, [dataset]);

  const threshold = stream?.calibration.percentiles[percentile] ?? 0;
  const run = useMemo(() => (stream && stream.videos[video] ? replay(stream, video, threshold, persistence) : null),
    [stream, video, threshold, persistence]);
  const total = stream?.videos[video]?.labels.length ?? 0;

  const last = useRef<number | null>(null);
  useEffect(() => {
    if (!playing || !stream || !total) { last.current = null; return; }
    let id = 0;
    const tick = (t: number) => {
      if (last.current !== null) {
        const advance = ((t - last.current) / 1000) * stream.fps * speed;
        setFrame((f) => (f + advance >= total - 1 ? 0 : f + advance));
      }
      last.current = t;
      id = requestAnimationFrame(tick);
    };
    id = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(id);
  }, [playing, speed, stream, total]);

  const totals = useMemo(() => (stream ? replayAll(stream, threshold, persistence) : null), [stream, threshold, persistence]);
  const check = useMemo(() => {
    if (!stream) return null;
    const logged = web.streaming.operating.filter((r) => r.dataset === dataset);
    const ok = logged.filter((r) => {
      const t = replayAll(stream, r.threshold, r.persistence);
      return t.alerts === r.alerts && t.false_alarms === r.false_alarms && t.events_detected === r.detected;
    }).length;
    return { ok, total: logged.length };
  }, [web, stream, dataset]);

  if (error) return <p className="text-danger">{error}</p>;
  if (!stream || !run) return <p className="text-secondary">Loading the logged scores…</p>;

  const f = Math.min(Math.floor(frame), total - 1);
  const full: (number | null)[] = Array(total).fill(null);
  run.score.forEach((s, i) => { full[i + stream.offset] = s; });
  const played = full.map((v, i) => (i <= f ? v : null));
  const scoreNow = full[f];
  const alertNow = run.alerts.some(([, b, e]) => b <= f && f <= e);
  const k = P.framesFor(persistence, stream.fps);

  return (
    <div className="row g-4">
      <div className="col-12">
        <div className="d-flex flex-wrap gap-3 align-items-center">
          <Seg label="Dataset" value={dataset} onChange={setDataset} options={[{ value: "ped2", label: "UCSD Ped2" }, { value: "avenue", label: "CUHK Avenue" }]} />
          <select className="form-select form-select-sm w-auto" value={video} aria-label="Test video"
            onChange={(e) => { setVideo(e.target.value); setFrame(0); }}>
            {Object.keys(stream.videos).map((v) => <option key={v} value={v}>Test video {v}</option>)}
          </select>
          <div className="d-flex align-items-center gap-2"><span className="small text-secondary">Threshold</span>
            <Seg label="Threshold percentile" value={percentile} onChange={setPercentile}
              options={["99.0", "99.5", "99.9"].map((p) => ({ value: p, label: `P${Number(p)}` }))} /></div>
          <div className="d-flex align-items-center gap-2"><span className="small text-secondary">Persistence</span>
            <Seg label="Persistence" value={persistence} onChange={setPersistence}
              options={stream.persistence_seconds.map((s) => ({ value: s, label: `${s} s` }))} /></div>
        </div>
      </div>
      <div className="col-xl-9">
        <div className="card"><div className="card-body">
          <div className="figure-head">
            <div><h3 className="h6 m-0">{stream.label}, test video {video}</h3>
              <p className="small text-secondary m-0">Logged score of the production model, replayed at {speed}× real time</p></div>
            <div className="d-flex gap-2 align-items-center">
              <Seg label="Speed" value={speed} onChange={setSpeed} options={[1, 2, 4, 8].map((s) => ({ value: s, label: `${s}×` }))} />
              <button type="button" className="btn btn-sm btn-outline-secondary" style={{ minWidth: 70 }} onClick={() => setPlaying((p) => !p)}>
                {playing ? "Pause" : "Play"}</button>
            </div>
          </div>
          <ScoreChart label={`Score over time for test video ${video}`} scores={played} upcoming={full} frames={total}
            threshold={threshold} alerts={run.alerts.filter(([, b]) => b <= f)} truth={stream.videos[video].labels}
            cursor={f} fps={stream.fps} onSeek={(x) => { setFrame(x); }} height={240} />
          <p className="small text-secondary mt-2 mb-0">Click the chart to jump. Grey bar: frames labelled abnormal.
            An alert needs {k} frames ({persistence} s) above the threshold.</p>
        </div></div>
      </div>
      <div className="col-xl-3">
        <div className="card h-100"><div className="card-body">
          <div className="small-caps">State</div>
          <div className="fs-4 fw-semibold mb-3" style={{ color: alertNow ? "var(--alert)" : undefined }}>{alertNow ? "Alert" : scoreNow === null ? "Warming up" : "Normal"}</div>
          <dl className="kv">
            <dt>Time</dt><dd>{(f / stream.fps).toFixed(1)} s</dd>
            <dt>Score</dt><dd>{scoreNow === null ? "–" : scoreNow.toFixed(3)}</dd>
            <dt>Ground truth</dt><dd>{stream.videos[video].labels[f] ? "abnormal" : "normal"}</dd>
            <dt>Events caught</dt><dd>{run.metrics.events_detected} / {run.metrics.events}</dd>
            <dt>False alarms</dt><dd>{run.metrics.false_alarms}</dd>
            <dt>Alert delay</dt><dd>{run.latency.map((l) => (l === null ? "missed" : `${l.toFixed(1)} s`)).join(", ") || "–"}</dd>
          </dl>
        </div></div>
      </div>
      {totals && check && (
        <div className="col-12">
          <div className="card"><div className="card-body d-flex flex-wrap gap-3 justify-content-between align-items-center">
            <div><div className="small-caps">All {Object.keys(stream.videos).length} test videos at these settings</div>
              <div>{totals.alerts} alerts · {totals.events_detected} of {totals.events} events caught · {totals.false_alarms} false alarms in{" "}
                {(totals.normal_seconds / 60).toFixed(1)} min of normal video</div></div>
            <div className="small d-flex align-items-center gap-2">
              <span className={`dot ${check.ok === check.total ? "ok" : "bad"}`} />
              Recomputed here: {check.ok} of {check.total} logged operating points match exactly
            </div>
          </div></div>
        </div>
      )}
    </div>
  );
}
