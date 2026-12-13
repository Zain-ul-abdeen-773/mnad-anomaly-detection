import { useState } from "react";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { C, Legend, Panel, Reveal, Screen, Seg, Tip, axisProps, useData } from "../components/ui";
import type { DatasetKey } from "../lib/types";

export default function Data() {
  const { web } = useData();
  const [ds, setDs] = useState<DatasetKey>("ped2");
  const info = web.datasets[ds];
  const testFrames = info.test.reduce((n, v) => n + v.frames, 0);
  const abnormal = info.test.reduce((n, v) => n + (v.abnormal ?? 0), 0);
  const events = info.test.reduce((n, v) => n + (v.events ?? 0), 0);
  const trainFrames = info.train.reduce((n, v) => n + v.frames, 0);
  const rows = info.test.map((v) => ({ video: v.video, normal: v.frames - (v.abnormal ?? 0), abnormal: v.abnormal ?? 0 }));
  const facts: [string, string][] = [
    ["Training videos", `${info.train.length} · ${trainFrames.toLocaleString()} frames, all normal`],
    ["Test videos", `${info.test.length} · ${testFrames.toLocaleString()} frames`],
    ["Abnormal test frames", `${abnormal.toLocaleString()} (${((100 * abnormal) / testFrames).toFixed(1)} %)`],
    ["Abnormal events", String(events)],
    ["Resolution · rate", `${info.resolution} · ${info.fps} fps`],
    ["Data version", `v${info.version} · ${info.files.toLocaleString()} files`],
  ];

  return (
    <Screen id="data" index="02" title="Two fixed cameras, normal footage only"
      claim={<>Training sees no anomaly at all: only people walking. Anything else in the test videos (cyclists,
        carts, skaters on Ped2; running, throwing, wrong direction on Avenue) must stand out as a failure to predict.</>}>
      <div className="d-flex mb-3"><Seg label="Dataset" value={ds} onChange={setDs}
        options={[{ value: "ped2", label: "UCSD Ped2" }, { value: "avenue", label: "CUHK Avenue" }]} /></div>
      <div className="row g-3">
        <div className="col-lg-4">
          <Reveal>
            <Panel title={info.label} src={`data/manifests/${ds}.json · sha256 ${info.content_sha256.slice(0, 16)}…`}>
              <table className="dtable"><tbody>
                {facts.map(([k, v]) => <tr key={k}><td className="muted">{k}</td><td className="r">{v}</td></tr>)}
              </tbody></table>
            </Panel>
          </Reveal>
        </div>
        <div className="col-lg-8">
          <Reveal delay={0.08}>
            <Panel title="Frames per test video" aside={<span className="label">stacked · frames</span>}
              note={ds === "ped2"
                ? "Most Ped2 test videos are abnormal for most of their length, so a frame-level AUC rewards ranking whole videos as much as spotting the moment an anomaly starts."
                : "Avenue anomalies are short and rare: a few seconds inside long normal stretches, which is what makes false alarms the hard part."}>
              <Legend items={[{ color: "#4a535e", label: "normal", box: true }, { color: C.red, label: "abnormal (ground truth)", box: true }]} />
              <div style={{ height: 260 }}>
                <ResponsiveContainer>
                  <BarChart data={rows} margin={{ top: 4, right: 4, left: -8, bottom: 0 }} barCategoryGap={3}>
                    <CartesianGrid vertical={false} stroke={C.grid} />
                    <XAxis dataKey="video" {...axisProps} />
                    <YAxis {...axisProps} width={46} />
                    <Tooltip cursor={{ fill: "rgba(255,255,255,0.04)" }} content={<Tip title={(l) => `test video ${l}`} />} />
                    <Bar dataKey="normal" name="normal" stackId="f" fill="#4a535e" isAnimationActive animationDuration={600} />
                    <Bar dataKey="abnormal" name="abnormal" stackId="f" fill={C.red} radius={[3, 3, 0, 0]} isAnimationActive animationDuration={600} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </Panel>
          </Reveal>
        </div>
      </div>
    </Screen>
  );
}
