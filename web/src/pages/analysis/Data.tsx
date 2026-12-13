import { useState } from "react";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Figure, Legend, Seg, Tip } from "../../components/ui";
import { useWeb } from "../../lib/data";
import { useAxis, useTheme } from "../../lib/theme";
import type { DatasetKey } from "../../lib/types";
import { SectionHead } from "../Analysis";

export default function Data() {
  const web = useWeb();
  const { c } = useTheme();
  const axis = useAxis();
  const [ds, setDs] = useState<DatasetKey>("ped2");
  const info = web.datasets[ds];
  const testFrames = info.test.reduce((n, v) => n + v.frames, 0);
  const abnormal = info.test.reduce((n, v) => n + (v.abnormal ?? 0), 0);
  const events = info.test.reduce((n, v) => n + (v.events ?? 0), 0);
  const trainFrames = info.train.reduce((n, v) => n + v.frames, 0);
  const rows = info.test.map((v) => ({ video: v.video, normal: v.frames - (v.abnormal ?? 0), abnormal: v.abnormal ?? 0 }));
  const facts: [string, string][] = [
    ["Training videos", `${info.train.length} (${trainFrames.toLocaleString()} frames, all normal)`],
    ["Test videos", `${info.test.length} (${testFrames.toLocaleString()} frames)`],
    ["Abnormal test frames", `${abnormal.toLocaleString()} (${((100 * abnormal) / testFrames).toFixed(1)} %)`],
    ["Abnormal events", String(events)],
    ["Resolution", info.resolution],
    ["Frame rate", `${info.fps} fps`],
    ["Data version", `v${info.version}, ${info.files.toLocaleString()} files`],
  ];

  return (
    <>
      <SectionHead title="Data"
        lead="Two fixed cameras. Training sees only normal footage, people walking, so anything else in the test videos (cyclists, carts and skaters on Ped2; running, throwing and loitering on Avenue) must show up as a failure to predict." />
      <div className="mb-3"><Seg label="Dataset" value={ds} onChange={setDs}
        options={[{ value: "ped2", label: "UCSD Ped2" }, { value: "avenue", label: "CUHK Avenue" }]} /></div>
      <div className="row g-3">
        <div className="col-xl-4">
          <Figure title={info.label} source={`data/manifests/${ds}.json`}>
            <table className="table"><tbody>
              {facts.map(([k, v]) => <tr key={k}><td className="text-secondary">{k}</td><td className="r">{v}</td></tr>)}
            </tbody></table>
            <div className="small text-secondary mt-2 hash" title={info.content_sha256}>content hash {info.content_sha256.slice(0, 16)}…</div>
          </Figure>
        </div>
        <div className="col-xl-8">
          <Figure title="Frames per test video" sub="Normal and abnormal frames, stacked"
            caption={ds === "ped2"
              ? "Most Ped2 test videos are abnormal for most of their length, so frame-level AUC rewards ranking whole videos as much as spotting the moment an anomaly starts."
              : "Avenue anomalies are short and rare inside long normal stretches, which makes false alarms the hard part."}>
            <Legend items={[{ color: c.muted, label: "normal", kind: "box" }, { color: c.alert, label: "abnormal (ground truth)", kind: "box" }]} />
            <div style={{ height: 280 }}>
              <ResponsiveContainer>
                <BarChart data={rows} margin={{ top: 4, right: 4, left: -6, bottom: 0 }} barCategoryGap={2}>
                  <CartesianGrid vertical={false} stroke={c.grid} />
                  <XAxis dataKey="video" {...axis} interval={ds === "avenue" ? 1 : 0} />
                  <YAxis {...axis} width={48} />
                  <Tooltip cursor={{ fill: c.grid }} content={<Tip digits={0} title={(l) => `Test video ${l}`} />} />
                  <Bar dataKey="normal" name="normal" stackId="f" fill={c.muted} isAnimationActive={false} />
                  <Bar dataKey="abnormal" name="abnormal" stackId="f" fill={c.alert} radius={[4, 4, 0, 0]} isAnimationActive={false} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </Figure>
        </div>
      </div>
    </>
  );
}
