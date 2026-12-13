import { motion } from "framer-motion";
import { useEffect, useMemo, useRef, useState } from "react";
import { C, Panel, Reveal, Screen, Seg, useData } from "../components/ui";
import { P, replay, replayAll } from "../lib/pipeline";
import type { DatasetKey } from "../lib/types";

const W = 900, H = 230, PAD = { l: 38, r: 10, t: 22, b: 26 };

export default function Stream() {
  const { web, streams } = useData();
  const [ds, setDs] = useState<DatasetKey>("ped2");
  const stream = streams[ds];
  const videos = Object.keys(stream.videos);
  const [video, setVideo] = useState("04");
  const [pct, setPct] = useState(stream.calibration.default_percentile);
  const [pers, setPers] = useState(0.5);
  const [speed, setSpeed] = useState(2);
  const [playing, setPlaying] = useState(true);
  const [frame, setFrame] = useState(0);

  useEffect(() => { // dataset change: pick a video with a detected event and reset
    setVideo(ds === "ped2" ? "04" : "01");
    setPct(streams[ds].calibration.default_percentile);
    setFrame(0);
  }, [ds, streams]);

  const threshold = stream.calibration.percentiles[pct];
  const run = useMemo(() => replay(stream, video, threshold, pers), [stream, video, threshold, pers]);
  const total = stream.videos[video]?.labels.length ?? 0;
  const k = P.framesFor(pers, stream.fps);

  // playback clock
  const last = useRef<number | null>(null);
  useEffect(() => {
    if (!playing) { last.current = null; return; }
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
  }, [playing, speed, stream.fps, total]);

  const f = Math.min(Math.floor(frame), total - 1);
  const x = (i: number) => PAD.l + (i / Math.max(1, total - 1)) * (W - PAD.l - PAD.r);
  const y = (v: number) => PAD.t + (1 - v) * (H - PAD.t - PAD.b);
  const path = run.score.map((s, i) => `${i ? "L" : "M"}${x(i + stream.offset).toFixed(1)},${y(s).toFixed(1)}`).join("");
  const scoreNow = f >= stream.offset ? run.score[f - stream.offset] : null;
  const activeAlert = run.alerts.find(([a, , c]) => a <= f && f <= c);
  const raisedSoFar = run.alerts.filter(([, b]) => b <= f).length;
  const inEvent = stream.videos[video].labels[f] === 1;

  // the logged operating curve, recomputed here from the same per-frame scores
  const check = useMemo(() => {
    const logged = web.streaming.operating.filter((r) => r.dataset === ds);
    let ok = 0;
    for (const r of logged) {
      const t = replayAll(stream, r.threshold, r.persistence);
      if (t.alerts === r.alerts && t.false_alarms === r.false_alarms && t.events_detected === r.detected) ok += 1;
    }
    return { ok, total: logged.length };
  }, [web, stream, ds]);
  const totals = useMemo(() => replayAll(stream, threshold, pers), [stream, threshold, pers]);

  return (
    <Screen id="stream" index="07" title="Replay a camera, frame by frame"
      claim={<>The logged per-frame scores of the production models, replayed through the same causal rule the
        live system uses. Change the threshold or the persistence and watch alerts appear or vanish.</>}>
      <div className="d-flex flex-wrap gap-2 align-items-center mb-3">
        <Seg label="Dataset" value={ds} onChange={setDs} options={[{ value: "ped2", label: "Ped2" }, { value: "avenue", label: "Avenue" }]} />
        <select className="field" value={video} onChange={(e) => { setVideo(e.target.value); setFrame(0); }} aria-label="Test video">
          {videos.map((v) => <option key={v} value={v}>test video {v}</option>)}
        </select>
        <span className="label ms-2">threshold</span>
        <Seg label="Threshold percentile" value={pct} onChange={setPct}
          options={Object.keys(stream.calibration.percentiles).filter((p) => Number(p) >= 95).map((p) => ({ value: p, label: `P${Number(p)}` }))} />
        <span className="label ms-2">persist</span>
        <Seg label="Persistence" value={pers} onChange={setPers}
          options={stream.persistence_seconds.map((s) => ({ value: s, label: `${s}s` }))} />
      </div>

      <div className="row g-3">
        <div className="col-xl-9">
          <Reveal>
            <Panel title={<>{stream.label} · test video {video}</>}
              aside={<div className="d-flex gap-2 align-items-center">
                <Seg label="Speed" value={speed} onChange={setSpeed} options={[1, 2, 4, 8].map((s) => ({ value: s, label: `${s}×` }))} />
                <button type="button" className="btn-ctl" onClick={() => setPlaying((p) => !p)}>{playing ? "pause" : "play"}</button>
              </div>}>
              <svg viewBox={`0 0 ${W} ${H}`} width="100%" role="img"
                aria-label={`Anomaly score over time for test video ${video}, with alerts and ground truth`}
                onClick={(e) => {
                  const box = (e.currentTarget as SVGSVGElement).getBoundingClientRect();
                  const px = ((e.clientX - box.left) / box.width) * W;
                  setFrame(Math.max(0, Math.min(total - 1, ((px - PAD.l) / (W - PAD.l - PAD.r)) * (total - 1))));
                }} style={{ cursor: "crosshair", display: "block" }}>
                {[0, 0.25, 0.5, 0.75, 1].map((v) => (
                  <g key={v}>
                    <line x1={PAD.l} x2={W - PAD.r} y1={y(v)} y2={y(v)} stroke={C.grid} />
                    <text x={PAD.l - 6} y={y(v) + 4} fill={C.tick} fontSize="10.5" textAnchor="end" fontFamily="var(--mono)">{v}</text>
                  </g>
                ))}
                {run.events.map(([s, e]) => (
                  <rect key={`gt${s}`} x={x(s)} width={Math.max(1, x(e) - x(s))} y={H - PAD.b + 6} height={6} fill="#8a8a8a" />
                ))}
                <text x={PAD.l - 6} y={H - PAD.b + 12} fill={C.tick} fontSize="10" textAnchor="end" fontFamily="var(--mono)">truth</text>
                {run.alerts.map(([a, b, c]) => (
                  <g key={`al${a}`}>
                    <rect x={x(a)} width={Math.max(1, x(c) - x(a))} y={PAD.t} height={H - PAD.t - PAD.b} fill={C.red} opacity={b <= f ? 0.14 : 0.04} />
                    <line x1={x(b)} x2={x(b)} y1={PAD.t - 8} y2={H - PAD.b} stroke={C.red} strokeWidth={1} opacity={b <= f ? 1 : 0.25} />
                    <text x={x(b) + 3} y={PAD.t - 10} fill={C.red} fontSize="10" fontFamily="var(--mono)" opacity={b <= f ? 1 : 0.3}>ALERT</text>
                  </g>
                ))}
                <line x1={PAD.l} x2={W - PAD.r} y1={y(threshold)} y2={y(threshold)} stroke={C.amber} strokeDasharray="5 4" />
                <text x={PAD.l + 4} y={y(threshold) - 5} fill={C.amber} fontSize="10.5" fontFamily="var(--mono)">threshold P{Number(pct)} = {threshold.toFixed(3)}</text>
                <defs><clipPath id="played"><rect x={0} y={0} width={x(f)} height={H} /></clipPath></defs>
                <path d={path} fill="none" stroke="#3a434d" strokeWidth={1.5} />
                <path d={path} fill="none" stroke={C.memory} strokeWidth={2} clipPath="url(#played)" />
                <line x1={x(f)} x2={x(f)} y1={PAD.t - 4} y2={H - PAD.b} stroke="#fff" strokeWidth={1} />
                {scoreNow !== null && <circle cx={x(f)} cy={y(scoreNow)} r={4} fill="#fff" />}
              </svg>
              <div className="d-flex justify-content-between mt-1">
                <span className="label">click to seek · grey bar = ground-truth abnormal · faint line = score still to come</span>
                <span className="label">k = {k} frames at {stream.fps} fps</span>
              </div>
            </Panel>
          </Reveal>
        </div>
        <div className="col-xl-3">
          <Reveal delay={0.06}>
            <div className="panel">
              <div className="label">state</div>
              <motion.div key={activeAlert ? "a" : "n"} initial={{ opacity: 0.2 }} animate={{ opacity: 1 }}
                className="mono" style={{ fontSize: 26, color: activeAlert && activeAlert[1] <= f ? C.red : "#fff", margin: "4px 0 10px" }}>
                {activeAlert && activeAlert[1] <= f ? "● ALERT" : "NORMAL"}
              </motion.div>
              <table className="dtable"><tbody>
                <tr><td className="muted">frame</td><td className="r">{f} / {total - 1}</td></tr>
                <tr><td className="muted">time</td><td className="r">{(f / stream.fps).toFixed(1)} s</td></tr>
                <tr><td className="muted">score</td><td className="r">{scoreNow === null ? "warm-up" : scoreNow.toFixed(3)}</td></tr>
                <tr><td className="muted">ground truth</td><td className="r" style={{ color: inEvent ? C.red : undefined }}>{inEvent ? "abnormal" : "normal"}</td></tr>
                <tr><td className="muted">alerts raised</td><td className="r">{raisedSoFar} / {run.metrics.alerts}</td></tr>
                <tr><td className="muted">events caught</td><td className="r">{run.metrics.events_detected} / {run.metrics.events}</td></tr>
                <tr><td className="muted">false alarms</td><td className="r">{run.metrics.false_alarms}</td></tr>
                <tr><td className="muted">alert delay</td><td className="r">{run.latency.map((l) => (l === null ? "missed" : `${l.toFixed(1)} s`)).join(", ") || "–"}</td></tr>
              </tbody></table>
            </div>
          </Reveal>
        </div>
        <div className="col-12">
          <div className="panel d-flex flex-wrap gap-4 align-items-center">
            <div><span className="label">all {videos.length} test videos at these settings</span>
              <div className="num" style={{ fontSize: 15 }}>{totals.alerts} alerts · {totals.events_detected}/{totals.events} events caught ·
                {" "}{totals.false_alarms} false alarms in {(totals.normal_seconds / 60).toFixed(1)} min of normal video</div></div>
            <div className="ms-auto detail">
              <span className={`dot ${check.ok === check.total ? "ok" : "bad"} d-inline-block me-2`} />
              <span className="mono" style={{ fontSize: 12.5 }}>self-check: {check.ok} / {check.total} logged operating points reproduced exactly</span>
            </div>
          </div>
        </div>
      </div>
    </Screen>
  );
}
