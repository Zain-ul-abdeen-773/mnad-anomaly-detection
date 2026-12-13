import { DotPlot, type DotRow } from "../../components/DotPlot";
import { Figure, Finding, Legend } from "../../components/ui";
import { useWeb } from "../../lib/data";
import { useTheme } from "../../lib/theme";
import { SectionHead } from "../Analysis";

const DS = { ped2: "Ped2", avenue: "Avenue" } as const;
const VAR = { pred: "prediction", recon: "reconstruction" } as const;
const range = (lo: number, hi = 100) => Array.from({ length: (hi - lo) / 5 + 1 }, (_, i) => lo + 5 * i);

export default function Accuracy() {
  const web = useWeb();
  const { c } = useTheme();
  const n = web.numbers;
  const configs = [...new Set(web.headline.map((r) => `${r.dataset}|${r.variant}|${r.epochs}`))];
  const rows: DotRow[] = configs.map((key) => {
    const [dataset, variant, epochs] = key.split("|");
    const pair = web.headline.filter((r) => `${r.dataset}|${r.variant}|${r.epochs}` === key);
    const mem = pair.find((r) => r.memory)!, nomem = pair.find((r) => !r.memory)!;
    return {
      label: `${DS[dataset as "ped2"]} ${VAR[variant as "pred"]}`, sub: `${epochs} epochs`,
      dots: [
        { x: nomem.paper, color: c.nomem, name: "no memory, paper", hollow: true },
        { x: mem.paper, color: c.memory, name: "memory, paper", hollow: true },
        { x: nomem.auc, color: c.nomem, name: "no memory, ours" },
        { x: mem.auc, color: c.memory, name: "memory, ours" },
      ],
    };
  });
  const lo = Math.floor(Math.min(...rows.flatMap((r) => r.dots.map((d) => d.x))) / 5) * 5;

  const seeds = [...new Set(web.seeds.map((s) => s.seed))].sort();
  const seedRows: DotRow[] = seeds.map((seed) => ({
    label: `Seed ${seed}`,
    dots: web.seeds.filter((s) => s.seed === seed).map((s) => ({ x: s.auc, color: s.memory ? c.memory : c.nomem, name: s.memory ? "memory" : "no memory" })),
  }));

  const boot: DotRow[] = web.bootstrap.auc.map((b) => {
    const memory = !b.run.includes("nomem");
    const words: Record<string, string> = { ped2: "Ped2", avenue: "Avenue", pred: "prediction", recon: "reconstruction", mem: "memory", nomem: "no memory" };
    const label = b.run.split("_").filter((t) => t !== "s2020").map((t) => {
      if (words[t]) return words[t];
      if (/^e\d+$/.test(t)) return `${t.slice(1)} ep.`;
      if (/^s\d{4}$/.test(t)) return `seed ${t.slice(1)}`;
      return t;
    }).join(" · ");
    return { label, dots: [{ x: b.auc!, color: memory ? c.memory : c.nomem, name: "frame AUC" }],
      interval: { low: b.low, high: b.high, color: memory ? c.memory : c.nomem } };
  });
  const bootLo = Math.floor(Math.min(...boot.map((b) => b.interval!.low)) / 5) * 5;

  return (
    <>
      <SectionHead title="Accuracy"
        lead="Frame-level ROC AUC on the test sets, computed with the paper's protocol (per-video min-max normalisation, fused score). The paper trained for 60 epochs; most runs here are 2 or 20 epochs, and the Ped2 prediction pair was also trained for 60." />
      <div className="row g-3">
        <div className="col-12">
          <Figure title="Ours against the paper" sub="Frame-level AUC (%), filled = ours, hollow = paper" source="results/summary.csv · Park et al. 2020, Table 1">
            <Legend items={[{ color: c.memory, label: "memory" }, { color: c.nomem, label: "no memory" }, { color: c.paper, label: "paper", kind: "ring" }]} />
            <DotPlot label="Frame AUC of each configuration, ours and the paper's" rows={rows} domain={[lo, 100]} ticks={range(lo)} />
          </Figure>
        </div>
        <div className="col-xl-5">
          <Figure title="Three seeds, Ped2 prediction, 2 epochs" source="results/ablations/A8.csv"
            caption={<>The memory's gain ranges from {n.seedGainMin} to {n.seedGainMax} points across seeds with the same data and code.</>}>
            <Legend items={[{ color: c.memory, label: "memory" }, { color: c.nomem, label: "no memory" }]} />
            <DotPlot label="Frame AUC per seed" rows={seedRows} domain={[85, 100]} ticks={[85, 90, 95, 100]} labelWidth={90} rowHeight={34} />
          </Figure>
        </div>
        <div className="col-xl-7">
          <Figure title="How certain is each number?" sub="95 % interval from resampling whole test videos" source="results/analysis/bootstrap_auc.csv"
            caption={<>{n.bootResamples} resamples. Intervals are several points wide; {n.bootSignificant} of {n.bootPairs} memory-against-no-memory differences exclude zero, and they point both ways.</>}>
            <DotPlot label="Bootstrap intervals of frame AUC" rows={boot} domain={[bootLo, 100]} ticks={range(bootLo)} labelWidth={230} rowHeight={28} />
          </Figure>
        </div>
        <div className="col-12">
          <Finding>The pipeline reproduces the paper's ordering on most configurations but not its absolute numbers, and
            the memory's effect is smaller than the variation between seeds. The test sets are small enough that one video
            moves the AUC by points.</Finding>
        </div>
      </div>
    </>
  );
}
