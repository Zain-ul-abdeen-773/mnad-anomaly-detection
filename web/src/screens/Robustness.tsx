import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { C, Kpi, Legend, Panel, Reveal, Screen, Tip, Verdict, axisProps, useData } from "../components/ui";

const MODELS = [
  { run: "ped2_pred_mem_e20_s2020", name: "memory, 20 ep", color: C.memory, dash: undefined },
  { run: "ped2_pred_nomem_e20_s2020", name: "no memory, 20 ep", color: C.nomem, dash: undefined },
  { run: "ped2_pred_mem_e2_s2020", name: "memory, 2 ep", color: C.memory, dash: "5 4" },
  { run: "ped2_pred_nomem_e2_s2020", name: "no memory, 2 ep", color: C.nomem, dash: "5 4" },
  { run: "ped2_pred_mem_aug_s2020", name: "memory + augmentation (E13)", color: C.violet, dash: undefined },
];
const CONDITIONS = [
  { key: "noise", title: "Gaussian noise σ", clean: "0" },
  { key: "brightness", title: "Brightness ×", clean: "1" },
  { key: "blur", title: "Blur kernel", clean: "1" },
  { key: "jpeg", title: "JPEG quality", clean: "100" },
];

export default function Robustness() {
  const { web } = useData();
  const n = web.numbers;
  const clean = Object.fromEntries(web.robustness.filter((r) => r.condition === "clean").map((r) => [r.run, r.auc]));
  const series = (condition: string, cleanLevel: string) => {
    const levels = [...new Set(web.robustness.filter((r) => r.condition === condition).map((r) => r.level))];
    const ordered = [cleanLevel, ...levels].sort((a, b) => condition === "jpeg" ? Number(b) - Number(a) : Number(a) - Number(b));
    return ordered.map((level) => {
      const row: Record<string, number | string> = { level };
      for (const m of MODELS) {
        row[m.run] = level === cleanLevel ? clean[m.run]
          : web.robustness.find((r) => r.condition === condition && r.level === level && r.run === m.run)?.auc ?? NaN;
      }
      return row;
    });
  };

  return (
    <Screen id="robustness" index="06" title="What breaks it"
      claim={<>Thirteen synthetic camera faults applied to the Ped2 test set, five models each. Darkening,
        compression and mild noise barely matter. Brightening does, and the memory does not protect against it.</>}>
      <Legend items={MODELS.map((m) => ({ color: m.color, label: m.name, dash: Boolean(m.dash) }))} />
      <div className="row g-3">
        {CONDITIONS.map((c, i) => (
          <div className="col-md-6 col-xl-3" key={c.key}>
            <Reveal delay={0.05 * i}>
              <Panel title={c.title} aside={<span className="label">AUC %</span>}>
                <div style={{ height: 210 }}>
                  <ResponsiveContainer>
                    <LineChart data={series(c.key, c.clean)} margin={{ top: 6, right: 16, left: -6, bottom: 0 }}>
                      <CartesianGrid vertical={false} stroke={C.grid} />
                      <XAxis dataKey="level" {...axisProps} />
                      <YAxis {...axisProps} domain={[20, 100]} ticks={[20, 40, 60, 80, 100]} width={36} />
                      <Tooltip content={<Tip unit=" %" title={(l) => `${c.title} ${l}${l === c.clean ? " (clean)" : ""}`} />} />
                      {MODELS.map((m) => (
                        <Line key={m.run} dataKey={m.run} name={m.name} stroke={m.color} strokeWidth={2}
                          strokeDasharray={m.dash} dot={{ r: 3, fill: m.color, stroke: "#13171c", strokeWidth: 1.5 }}
                          animationDuration={800} />
                      ))}
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </Panel>
            </Reveal>
          </div>
        ))}
        <div className="col-lg-7">
          <Reveal>
            <Verdict tag="E4 verdict">The 20-epoch memory model loses more than its no-memory twin in
              {" "}{n.robustMemWorseCells} of {n.robustCells} corruptions (mean change {n.robustMeanMemTwenty} against
              {" "}{n.robustMeanNomemTwenty} points). The hypothesis that normal prototypes add robustness is not supported.</Verdict>
            <Verdict tag="E13 verdict">Training with brightness ×0.7 to ×1.3 and noise did the opposite of what was
              intended: it costs {n.augCleanCost} points on clean video and collapses when the scene brightens, even at
              ×1.2, inside its own training range. At ×1.5 its PSNR-only AUC is {n.brightHighAugPsnrAuc} %, below
              chance: abnormal frames are predicted better than normal ones. The cause is not isolated; it is one run.</Verdict>
          </Reveal>
        </div>
        <div className="col-lg-5">
          <div className="row g-3">
            <div className="col-6"><Kpi label="Augmented, clean" value={n.augCleanAuc} unit="%" sub={<>baseline {web.robustness.find((r) => r.condition === "clean" && r.run === "ped2_pred_mem_e2_s2020")?.auc.toFixed(2)}</>} /></div>
            <div className="col-6"><Kpi label="Augmented, bright ×1.5" value={n.brightHighAugAuc} unit="%" sub={<>baseline {n.brightHighBaseAuc}</>} /></div>
          </div>
        </div>
      </div>
    </Screen>
  );
}
