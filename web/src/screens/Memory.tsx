import { Bar, BarChart, CartesianGrid, Cell, Line, LineChart, ReferenceArea, ReferenceLine, ResponsiveContainer,
  Tooltip, XAxis, YAxis } from "recharts";
import { C, Legend, Panel, Reveal, Screen, Tip, Verdict, axisProps, useData } from "../components/ui";
import type { SettingRow } from "../lib/types";

const SWEEPS = [
  { key: "A2" as const, title: "A2 · memory size M", label: (r: SettingRow) => `M=${r.value}` },
  { key: "A3" as const, title: "A3 · loss weight λc = λs", label: (r: SettingRow) => `λ=${Number(r.value)}` },
  { key: "A6" as const, title: "A6 · read temperature τ", label: (r: SettingRow) => `τ=${Number(r.value)}` },
];

const dot = (color: string) => ({ r: 4, fill: color, stroke: "#13171c", strokeWidth: 2 });

function Sweep({ rows, title, label, band }:
  { rows: SettingRow[]; title: string; label: (r: SettingRow) => string; band: [number, number] }) {
  const data = rows.map((r) => ({ x: label(r) + (r.setting.includes("paper") ? " ★" : ""), fused: r.auc, psnr: r.psnr_only, dist: r.dist_only }));
  const margin = { top: 6, right: 22, left: -4, bottom: 0 };
  return (
    <Panel title={title}>
      <div style={{ height: 150 }}>
        <ResponsiveContainer>
          <LineChart data={data} margin={margin} syncId={title}>
            <CartesianGrid vertical={false} stroke={C.grid} />
            <ReferenceArea y1={band[0]} y2={band[1]} fill="#ffffff" fillOpacity={0.06} stroke="none" />
            <XAxis dataKey="x" {...axisProps} interval={0} hide />
            <YAxis {...axisProps} domain={[88, 97]} ticks={[88, 91, 94, 97]} width={34} />
            <Tooltip content={<Tip unit=" %" />} />
            <Line dataKey="fused" name="fused score" stroke={C.memory} strokeWidth={2} dot={dot(C.memory)} animationDuration={700} />
            <Line dataKey="psnr" name="PSNR only" stroke={C.aqua} strokeWidth={2} dot={dot(C.aqua)} animationDuration={700} />
          </LineChart>
        </ResponsiveContainer>
      </div>
      <div style={{ height: 120 }}>
        <ResponsiveContainer>
          <LineChart data={data} margin={margin} syncId={title}>
            <CartesianGrid vertical={false} stroke={C.grid} />
            <ReferenceLine y={50} stroke={C.axis} strokeDasharray="3 3" />
            <XAxis dataKey="x" {...axisProps} interval={0} />
            <YAxis {...axisProps} domain={[45, 95]} ticks={[50, 70, 90]} width={34} />
            <Tooltip content={<Tip unit=" %" />} />
            <Line dataKey="dist" name="distance only" stroke={C.violet} strokeWidth={2} dot={dot(C.violet)} animationDuration={700} />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </Panel>
  );
}

export default function Memory() {
  const { web } = useData();
  const n = web.numbers;
  const band: [number, number] = [Number(n.seedBandLow), Number(n.seedBandHigh)];
  const usage = web.retraining.usage.map((u) => ({ setting: u.setting.replace("lambda", "λ").replace("tau", "τ"),
    busiest: u.busiest, items: u.items, usedCount: u.used, cosine: u.cosine }));

  return (
    <Screen id="memory" index="05" title="What the memory actually does"
      claim={<>Eight models retrained, each with one memory setting changed. The settings matter mainly through
        the memory distance, and with the paper's settings most of the memory is never used.</>}>
      <Legend items={[{ color: C.memory, label: "fused score (deployed)" }, { color: C.aqua, label: "PSNR only" },
        { color: C.violet, label: "memory distance only (lower panels; dashed = chance)" },
        { color: "#3a4048", label: `seed range of the paper setting (${n.seedBandLow}–${n.seedBandHigh})`, box: true }]} />
      <div className="row g-3">
        {SWEEPS.map((s, i) => (
          <div className="col-lg-4" key={s.key}>
            <Reveal delay={0.06 * i}><Sweep rows={web.retraining[s.key]} title={s.title} label={s.label} band={band} /></Reveal>
          </div>
        ))}
        <div className="col-lg-7">
          <Reveal>
            <Panel title="Share of queries read from the busiest item" src="results/analysis/memory_ablation_usage.csv"
              note={<>With the paper's settings two of ten items do almost all the work. Strong memory losses (λ = 1)
                collapse it onto one item; without them (λ = 0) all ten are used.</>}>
              <div style={{ height: 300 }}>
                <ResponsiveContainer>
                  <BarChart data={usage} layout="vertical" margin={{ top: 0, right: 16, left: 8, bottom: 0 }} barCategoryGap={4}>
                    <CartesianGrid horizontal={false} stroke={C.grid} />
                    <XAxis type="number" domain={[0, 100]} {...axisProps} unit="%" />
                    <YAxis type="category" dataKey="setting" {...axisProps} width={140} />
                    <ReferenceLine x={90} stroke={C.red} strokeDasharray="4 3" label={{ value: "collapse 90 %", fill: C.red, fontSize: 11, position: "insideTopRight" }} />
                    <Tooltip cursor={{ fill: "rgba(255,255,255,0.04)" }} content={<Tip unit=" %" />} />
                    <Bar dataKey="busiest" name="busiest item" radius={[0, 3, 3, 0]} animationDuration={700}>
                      {usage.map((u) => <Cell key={u.setting} fill={u.busiest >= 90 ? C.red : C.memory} />)}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </Panel>
          </Reveal>
        </div>
        <div className="col-lg-5">
          <Reveal delay={0.08}>
            <Panel title="Items in use, and how distinct they are" src="results/analysis/memory_ablation_usage.csv"
              note="Used = items that receive more than 1 % of test queries. Cosine = mean similarity between items; near 0 means distinct prototypes.">
              <table className="dtable">
                <thead><tr><th>Setting</th><th className="r">Used</th><th className="r">Cosine</th></tr></thead>
                <tbody>
                  {usage.map((u) => (
                    <tr key={u.setting}><td className="mono" style={{ fontSize: 12.5 }}>{u.setting}</td>
                      <td className="r">{u.usedCount} / {u.items}</td><td className="r">{u.cosine.toFixed(2)}</td></tr>
                  ))}
                </tbody>
              </table>
            </Panel>
          </Reveal>
        </div>
        <div className="col-12">
          <Verdict tag="Finding">{n.retrainOutsideSeedBand} settings land above the seed range of the paper setting, each by
            less than that range is wide, and each is a single run. In A2 and A6 the fused score ranks the settings
            exactly as the memory distance alone does; in A3 it does not.</Verdict>
        </div>
      </div>
    </Screen>
  );
}
