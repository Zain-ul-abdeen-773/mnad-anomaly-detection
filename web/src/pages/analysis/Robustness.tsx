import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Figure, Finding, Legend, Stat, Tip } from "../../components/ui";
import { useWeb } from "../../lib/data";
import { useAxis, useTheme } from "../../lib/theme";
import { SectionHead } from "../Analysis";

const CONDITIONS = [
  { key: "noise", title: "Gaussian noise", unit: "σ", clean: "0" },
  { key: "brightness", title: "Brightness", unit: "×", clean: "1" },
  { key: "blur", title: "Blur", unit: "kernel", clean: "1" },
  { key: "jpeg", title: "JPEG compression", unit: "quality", clean: "100" },
];

export default function Robustness() {
  const web = useWeb();
  const { c } = useTheme();
  const axis = useAxis();
  const n = web.numbers;
  const MODELS = [
    { run: "ped2_pred_mem_e20_s2020", name: "memory, 20 epochs", color: c.memory, dash: undefined },
    { run: "ped2_pred_nomem_e20_s2020", name: "no memory, 20 epochs", color: c.nomem, dash: undefined },
    { run: "ped2_pred_mem_e2_s2020", name: "memory, 2 epochs", color: c.memory, dash: "5 4" },
    { run: "ped2_pred_nomem_e2_s2020", name: "no memory, 2 epochs", color: c.nomem, dash: "5 4" },
    { run: "ped2_pred_mem_aug_s2020", name: "memory + augmentation", color: c.violet, dash: undefined },
  ];
  const clean = Object.fromEntries(web.robustness.filter((r) => r.condition === "clean").map((r) => [r.run, r.auc]));
  const series = (condition: string, cleanLevel: string) => {
    const levels = [...new Set(web.robustness.filter((r) => r.condition === condition).map((r) => r.level))];
    const ordered = [cleanLevel, ...levels].sort((a, b) => (condition === "jpeg" ? Number(b) - Number(a) : Number(a) - Number(b)));
    return ordered.map((level) => {
      const row: Record<string, number | string> = { level };
      for (const m of MODELS) {
        row[m.run] = level === cleanLevel ? clean[m.run]
          : web.robustness.find((r) => r.condition === condition && r.level === level && r.run === m.run)?.auc ?? NaN;
      }
      return row;
    });
  };
  const baseClean = web.robustness.find((r) => r.condition === "clean" && r.run === "ped2_pred_mem_e2_s2020")?.auc;

  return (
    <>
      <SectionHead title="Robustness"
        lead="Thirteen synthetic camera faults applied to the Ped2 test set and scored by five models. Darkening, compression and mild noise barely matter; brightening does, and the memory does not protect against it." />
      <Legend items={MODELS.map((m) => ({ color: m.color, label: m.name, kind: m.dash ? "dash" as const : "line" as const }))} />
      <div className="row g-3">
        {CONDITIONS.map((cond) => (
          <div className="col-md-6" key={cond.key}>
            <Figure title={cond.title} sub={`Frame AUC (%) against ${cond.unit}; the first point is clean video`}>
              <div style={{ height: 220 }}>
                <ResponsiveContainer>
                  <LineChart data={series(cond.key, cond.clean)} margin={{ top: 6, right: 12, left: -6, bottom: 0 }}>
                    <CartesianGrid vertical={false} stroke={c.grid} />
                    <XAxis dataKey="level" {...axis} />
                    <YAxis {...axis} domain={[20, 100]} ticks={[20, 40, 60, 80, 100]} width={38} />
                    <Tooltip content={<Tip unit=" %" title={(l) => `${cond.title}, ${cond.unit} ${l}${l === cond.clean ? " (clean)" : ""}`} />} />
                    {MODELS.map((m) => (
                      <Line key={m.run} dataKey={m.run} name={m.name} stroke={m.color} strokeWidth={2} strokeDasharray={m.dash}
                        dot={{ r: 3, fill: m.color, stroke: c.surface, strokeWidth: 1.5 }} isAnimationActive={false} />
                    ))}
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </Figure>
          </div>
        ))}
        <div className="col-6 col-lg-3"><Stat label="Augmented model, clean" value={n.augCleanAuc} unit="%" detail={baseClean ? `baseline ${baseClean.toFixed(2)}` : undefined} /></div>
        <div className="col-6 col-lg-3"><Stat label="Augmented, brightness ×1.5" value={n.brightHighAugAuc} unit="%" detail={`baseline ${n.brightHighBaseAuc}`} /></div>
        <div className="col-lg-6 d-grid gap-3">
          <Finding negative title="Memory and robustness">The 20-epoch memory model loses more than its no-memory twin in
            {" "}{n.robustMemWorseCells} of {n.robustCells} faults (mean change {n.robustMeanMemTwenty} against {n.robustMeanNomemTwenty} points).
            The idea that normal prototypes add robustness is not supported.</Finding>
        </div>
        <div className="col-12">
          <Finding negative title="Training with augmentation">Training with brightness ×0.7 to ×1.3 and noise did the opposite
            of what was intended: it costs {n.augCleanCost} points on clean video and collapses when the scene brightens, even
            at ×1.2, inside its own training range. At ×1.5 its PSNR-only AUC is {n.brightHighAugPsnrAuc} %, below chance. The
            cause is not isolated; it is a single run.</Finding>
        </div>
      </div>
    </>
  );
}
