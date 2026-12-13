import { useState } from "react";
import { Link } from "react-router-dom";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Figure, Finding, Seg, Stat, Tip } from "../../components/ui";
import { useWeb } from "../../lib/data";
import { useAxis, useTheme } from "../../lib/theme";
import type { DatasetKey } from "../../lib/types";
import { SectionHead } from "../Analysis";

export default function Streaming() {
  const web = useWeb();
  const { c } = useTheme();
  const axis = useAxis();
  const n = web.numbers;
  const [ds, setDs] = useState<DatasetKey>("ped2");
  const rows = web.streaming.operating.filter((r) => r.dataset === ds);
  const persistences = [...new Set(rows.map((r) => r.persistence))].sort((a, b) => a - b);
  const percentiles = [...new Set(rows.map((r) => r.percentile))].sort((a, b) => a - b);
  const latency = web.streaming.latency.filter((r) => r.dataset === ds);
  const speed = web.streaming.speed.map((s) => ({ ...s, label: s.setting.replace(", memory", "").replace(", no memory", " (no memory)")
    .replace("PyTorch ", "").replace("End-to-end streaming pipeline", "Whole pipeline") }));

  return (
    <>
      <SectionHead title="Streaming alerts"
        lead={<>The offline benchmark scores whole videos at once. A live system cannot: it scores each frame as it arrives,
          with bounds learnt from normal training video, smooths causally and raises an alert only after the score stays high.
          This section measures that system. You can replay it on the <Link to="/demo/replay">demo page</Link>.</>} />
      <div className="row g-3 mb-3">
        <div className="col-6 col-xl-3"><Stat label="Ped2 AUC, offline" value={n.onlinePedOffline} unit="%" detail="per-video normalisation" /></div>
        <div className="col-6 col-xl-3"><Stat label="Ped2 AUC, streaming" value={n.onlinePedOnline} unit="%" detail={`price of being causal: ${n.onlinePedPrice}`} /></div>
        <div className="col-6 col-xl-3"><Stat label="Median alert delay" value={n.latPedMedian} unit="s" detail={`Ped2; Avenue ${n.latAvenueMedian} s`} /></div>
        <div className="col-6 col-xl-3"><Stat label="Alert box on target" value={n.locHit} unit="%" detail="Ped2 alert frames whose box touches the anomaly" /></div>
      </div>
      <div className="mb-3"><Seg label="Dataset" value={ds} onChange={setDs} options={[{ value: "ped2", label: "UCSD Ped2" }, { value: "avenue", label: "CUHK Avenue" }]} /></div>
      <div className="row g-3">
        <div className="col-xl-7">
          <Figure title="Events caught at each setting" sub="Events detected / false alarms, over all test videos"
            source="results/analysis/operating_curve.csv"
            caption="Threshold: a percentile of the score on normal calibration video. Persistence: how long the score must stay above it. Ped2 has no false alarm at any setting; on Avenue the looser settings start to raise them. The cost of a stricter setting is missed events.">
            <div className="table-wrap">
              <table className="table">
                <thead><tr><th>Threshold</th>{persistences.map((p) => <th key={p} className="r">{p} s</th>)}</tr></thead>
                <tbody>
                  {percentiles.map((pc) => (
                    <tr key={pc}>
                      <td>P{pc}</td>
                      {persistences.map((p) => {
                        const r = rows.find((x) => x.percentile === pc && x.persistence === p);
                        return <td key={p} className="r">{r ? <>{r.detected} / {r.events}{r.false_alarms ? <span className="text-danger"> · {r.false_alarms} FA</span> : ""}</> : "–"}</td>;
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Figure>
        </div>
        <div className="col-xl-5">
          <Figure title="Alert delay per event" sub="Seconds from event start to alert, default setting" source="results/analysis/event_latency.csv"
            caption={`${latency.filter((l) => l.detected).length} of ${latency.length} events raise an alert; missed events are shown at zero in grey.`}>
            <div style={{ height: 260 }}>
              <ResponsiveContainer>
                <BarChart data={latency.map((l, i) => ({ event: `${l.video}${latency.filter((x) => x.video === l.video).length > 1 ? `-${i}` : ""}`,
                  delay: l.latency ?? 0, detected: l.detected }))} margin={{ top: 4, right: 4, left: -10, bottom: 0 }} barCategoryGap={2}>
                  <CartesianGrid vertical={false} stroke={c.grid} />
                  <XAxis dataKey="event" {...axis} interval={ds === "avenue" ? 3 : 0} />
                  <YAxis {...axis} width={40} unit=" s" />
                  <Tooltip cursor={{ fill: c.grid }} content={<Tip unit=" s" digits={1} title={(l) => `Video ${l}`} />} />
                  <Bar dataKey="delay" name="delay" fill={c.memory} radius={[3, 3, 0, 0]} isAnimationActive={false} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </Figure>
        </div>
        <div className="col-12">
          <Figure title="Speed" sub="Frames per second, Ped2 memory model unless noted" source="results/analysis/speed_table.csv"
            caption="Measured on a laptop with an RTX 4050 GPU. The CPU rows are what the scoring server gets without a GPU; in a browser, WebGPU is much faster than CPU WebAssembly.">
            <div className="table-wrap">
              <table className="table">
                <thead><tr><th>Setting</th><th>Device</th><th className="r">ms / frame</th><th className="r">fps</th></tr></thead>
                <tbody>{speed.map((s) => <tr key={s.setting}><td>{s.label}</td><td className="text-secondary">{s.device.includes("NVIDIA") ? "GPU" : "CPU"}</td>
                  <td className="r">{s.ms.toFixed(1)}</td><td className="r">{s.fps.toFixed(1)}</td></tr>)}</tbody>
              </table>
            </div>
          </Figure>
        </div>
        <div className="col-12">
          <Finding negative title="What streaming costs">Scoring causally costs {n.onlinePedPrice} AUC points on Ped2 and changes Avenue
            by {n.onlineAvenuePrice}. At the default setting (P99.5, 0.5 s) there is no false alarm on either dataset, and the system
            catches {n.opPedDefaultDetected} of {n.opPedEvents} Ped2 events and {n.opAvenueDefaultDetected} of {n.opAvenueEvents} Avenue events.</Finding>
        </div>
      </div>
    </>
  );
}
