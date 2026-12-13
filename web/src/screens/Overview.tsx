import { useEffect, useState } from "react";
import { Kpi, Reveal, Screen, Seg, useData } from "../components/ui";
import type { DatasetKey } from "../lib/types";

function Clock() {
  const [now, setNow] = useState(() => new Date());
  useEffect(() => { const t = setInterval(() => setNow(new Date()), 1000); return () => clearInterval(t); }, []);
  return <span>{now.toISOString().slice(0, 19).replace("T", " ")}</span>;
}

export default function Overview() {
  const { web } = useData();
  const [cam, setCam] = useState<DatasetKey>("ped2");
  const head = (dataset: string, epochs: number) =>
    web.headline.find((r) => r.dataset === dataset && r.variant === "pred" && r.memory && r.epochs === epochs)!;
  const ped = head("ped2", 20), avenue = head("avenue", 2);
  const stream = web.streaming.speed.find((r) => r.setting.startsWith("End-to-end")) ?? web.streaming.speed[0];
  const latency = web.numbers.latPedMedian;

  return (
    <Screen id="overview" index="01" title="Watching for what does not belong"
      claim={<>A model learns what normal footage of one camera looks like, predicts each next frame, and raises
        an alert when its prediction keeps failing. This is a re-implementation of MNAD (Park et al., CVPR 2020)
        with a streaming alert layer, measured on UCSD Ped2 and CUHK Avenue.</>}>
      <div className="row g-3">
        <div className="col-lg-7">
          <Reveal>
            <div className="feed">
              <img src={`media/feed_${cam}.gif`} alt={`Replay of a ${web.datasets[cam].label} test video with the score strip and alert boxes`} />
              <div className="overlay">
                <span className="corner c1" /><span className="corner c2" /><span className="corner c3" /><span className="corner c4" />
                <div className="tl"><span className="dot live" />REPLAY · {web.datasets[cam].label.toUpperCase()}</div>
                <div className="tr"><Clock /></div>
              </div>
            </div>
            <div className="d-flex justify-content-between align-items-center mt-2">
              <span className="label">Recorded test footage, scored by the production model; red box = alert</span>
              <Seg label="Camera" value={cam} onChange={setCam}
                options={[{ value: "ped2", label: "Ped2" }, { value: "avenue", label: "Avenue" }]} />
            </div>
          </Reveal>
        </div>
        <div className="col-lg-5">
          <div className="row g-3">
            <div className="col-6"><Reveal delay={0.05}><Kpi label="Ped2 frame AUC" value={ped.auc.toFixed(2)} unit="%"
              sub={<>memory model, {ped.epochs} epochs · paper {ped.paper.toFixed(1)}</>} /></Reveal></div>
            <div className="col-6"><Reveal delay={0.1}><Kpi label="Avenue frame AUC" value={avenue.auc.toFixed(2)} unit="%"
              sub={<>memory model, {avenue.epochs} epochs · paper {avenue.paper.toFixed(1)}</>} /></Reveal></div>
            <div className="col-6"><Reveal delay={0.15}><Kpi label="Median alert delay" value={latency} unit="s"
              sub="Ped2, from event start to alert, detected events" /></Reveal></div>
            <div className="col-6"><Reveal delay={0.2}><Kpi label="Live throughput" value={stream.fps.toFixed(0)} unit="fps"
              sub="whole streaming pipeline, memory model, laptop GPU" /></Reveal></div>
            <div className="col-12">
              <Reveal delay={0.25}>
                <div className="panel">
                  <div className="label mb-2">How to read this site</div>
                  <ol className="m-0 ps-3" style={{ fontSize: 14 }}>
                    <li>Data and method (02, 03): what the model sees and how a score becomes an alert.</li>
                    <li>Results (04 to 06): accuracy against the paper, what the memory does, what breaks it.</li>
                    <li>Live (07, 08): replay the logged scores, or send a clip to the deployed model.</li>
                    <li>Operations (09): how data, models and this site are versioned and shipped.</li>
                  </ol>
                </div>
              </Reveal>
            </div>
          </div>
        </div>
      </div>
    </Screen>
  );
}
