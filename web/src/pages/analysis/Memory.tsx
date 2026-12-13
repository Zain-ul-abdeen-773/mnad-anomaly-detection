import { Bar, BarChart, CartesianGrid, Cell, Line, LineChart, ReferenceArea, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Figure, Finding, Legend, Tip } from "../../components/ui";
import { useWeb } from "../../lib/data";
import { useAxis, useTheme } from "../../lib/theme";
import type { SettingRow } from "../../lib/types";
import { SectionHead } from "../Analysis";

const SWEEPS = [
  { key: "A2" as const, title: "Memory size M", label: (r: SettingRow) => `M=${r.value}` },
  { key: "A3" as const, title: "Loss weight λc = λs", label: (r: SettingRow) => `λ=${Number(r.value)}` },
  { key: "A6" as const, title: "Read temperature τ", label: (r: SettingRow) => `τ=${Number(r.value)}` },
];

function Sweep({ rows, title, label, band }: { rows: SettingRow[]; title: string; label: (r: SettingRow) => string; band: [number, number] }) {
  const { c } = useTheme();
  const axis = useAxis();
  const data = rows.map((r) => ({ x: label(r) + (r.setting.includes("paper") ? " *" : ""), fused: r.auc, psnr: r.psnr_only, dist: r.dist_only }));
  const dot = (color: string) => ({ r: 4, fill: color, stroke: c.surface, strokeWidth: 2 });
  return (
    <Figure title={title} sub="* = the paper's setting">
      <div style={{ height: 160 }}>
        <ResponsiveContainer>
          <LineChart data={data} margin={{ top: 6, right: 16, left: -6, bottom: 0 }} syncId={title}>
            <CartesianGrid vertical={false} stroke={c.grid} />
            <ReferenceArea y1={band[0]} y2={band[1]} fill={c.ink} fillOpacity={0.06} stroke="none" />
            <XAxis dataKey="x" {...axis} interval={0} hide />
            <YAxis {...axis} domain={[88, 97]} ticks={[88, 91, 94, 97]} width={34} />
            <Tooltip content={<Tip unit=" %" />} />
            <Line dataKey="fused" name="fused score" stroke={c.memory} strokeWidth={2} dot={dot(c.memory)} isAnimationActive={false} />
            <Line dataKey="psnr" name="PSNR only" stroke={c.aqua} strokeWidth={2} dot={dot(c.aqua)} isAnimationActive={false} />
          </LineChart>
        </ResponsiveContainer>
      </div>
      <div style={{ height: 130 }}>
        <ResponsiveContainer>
          <LineChart data={data} margin={{ top: 6, right: 16, left: -6, bottom: 0 }} syncId={title}>
            <CartesianGrid vertical={false} stroke={c.grid} />
            <ReferenceLine y={50} stroke={c.axis} strokeDasharray="3 3" />
            <XAxis dataKey="x" {...axis} interval={0} />
            <YAxis {...axis} domain={[45, 95]} ticks={[50, 70, 90]} width={34} />
            <Tooltip content={<Tip unit=" %" />} />
            <Line dataKey="dist" name="distance only" stroke={c.violet} strokeWidth={2} dot={dot(c.violet)} isAnimationActive={false} />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </Figure>
  );
}

export default function Memory() {
  const web = useWeb();
  const { c } = useTheme();
  const axis = useAxis();
  const n = web.numbers;
  const band: [number, number] = [Number(n.seedBandLow), Number(n.seedBandHigh)];
  const usage = web.retraining.usage.map((u) => ({ setting: u.setting.replace("lambda", "λ").replace("tau", "τ"),
    busiest: u.busiest, items: u.items, used: u.used, cosine: u.cosine }));

  return (
    <>
      <SectionHead title="The memory"
        lead="Eight extra models were trained, each with one memory setting changed, to see what the memory actually contributes. The top panels show frame AUC of the deployed fused score and of prediction error alone; the lower panels show the memory distance alone (dashed line = chance)." />
      <Legend items={[{ color: c.memory, label: "fused score (deployed)" }, { color: c.aqua, label: "PSNR only" },
        { color: c.violet, label: "memory distance only" }, { color: c.muted, label: `seed range of the paper setting (${n.seedBandLow}–${n.seedBandHigh})`, kind: "box" }]} />
      <div className="row g-3 align-items-start">
        {SWEEPS.map((s) => (
          <div className="col-md-6 col-xxl-4" key={s.key}><Sweep rows={web.retraining[s.key]} title={s.title} label={s.label} band={band} /></div>
        ))}
        <div className="col-xl-7">
          <Figure title="Share of reads taken by the busiest item" source="results/analysis/memory_ablation_usage.csv"
            caption="With the paper's settings two of ten items do almost all the work. Strong memory losses (λ = 1) collapse it onto one item; without them (λ = 0) all ten are used.">
            <div style={{ height: 300 }}>
              <ResponsiveContainer>
                <BarChart data={usage} layout="vertical" margin={{ top: 0, right: 16, left: 0, bottom: 0 }} barCategoryGap={4}>
                  <CartesianGrid horizontal={false} stroke={c.grid} />
                  <XAxis type="number" domain={[0, 100]} {...axis} unit="%" />
                  <YAxis type="category" dataKey="setting" {...axis} width={140} />
                  <ReferenceLine x={90} stroke={c.alert} strokeDasharray="4 3" />
                  <Tooltip cursor={{ fill: c.grid }} content={<Tip unit=" %" />} />
                  <Bar dataKey="busiest" name="busiest item" radius={[0, 4, 4, 0]} isAnimationActive={false}>
                    {usage.map((u) => <Cell key={u.setting} fill={u.busiest >= 90 ? c.alert : c.memory} />)}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </Figure>
        </div>
        <div className="col-xl-5">
          <Figure title="Items in use and how distinct they are" source="results/analysis/memory_ablation_usage.csv"
            caption="Used: items receiving more than 1 % of test reads. Cosine: mean similarity between items, near 0 for distinct prototypes.">
            <div className="table-wrap">
              <table className="table">
                <thead><tr><th>Setting</th><th className="r">Used</th><th className="r">Cosine</th></tr></thead>
                <tbody>{usage.map((u) => <tr key={u.setting}><td>{u.setting}</td><td className="r">{u.used} / {u.items}</td><td className="r">{u.cosine.toFixed(2)}</td></tr>)}</tbody>
              </table>
            </div>
          </Figure>
        </div>
        <div className="col-12">
          <Finding>{n.retrainOutsideSeedBand} settings land above the seed range of the paper setting, each by less than
            that range is wide, and each is a single run. In the memory-size and temperature sweeps the fused score ranks the
            settings exactly as the memory distance alone does; in the loss-weight sweep it does not.</Finding>
        </div>
      </div>
    </>
  );
}
