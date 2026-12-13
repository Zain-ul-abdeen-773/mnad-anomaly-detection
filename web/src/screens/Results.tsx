import { DotPlot, type DotRow } from "../components/DotPlot";
import { C, Legend, Panel, Reveal, Screen, Verdict, useData } from "../components/ui";

const DS = { ped2: "Ped2", avenue: "Avenue" } as const;
const VAR = { pred: "prediction", recon: "reconstruction" } as const;

export default function Results() {
  const { web } = useData();
  const n = web.numbers;
  const configs = Array.from(new Set(web.headline.map((r) => `${r.dataset}|${r.variant}|${r.epochs}`)));
  const rows: DotRow[] = configs.map((key) => {
    const [dataset, variant, epochs] = key.split("|");
    const pair = web.headline.filter((r) => `${r.dataset}|${r.variant}|${r.epochs}` === key);
    const mem = pair.find((r) => r.memory)!, nomem = pair.find((r) => !r.memory)!;
    return {
      label: `${DS[dataset as "ped2"]} ${VAR[variant as "pred"]}`, sub: `${epochs} epochs`,
      dots: [
        { x: nomem.paper, color: C.nomem, name: "no memory, paper", hollow: true },
        { x: mem.paper, color: C.memory, name: "memory, paper", hollow: true },
        { x: nomem.auc, color: C.nomem, name: "no memory, ours" },
        { x: mem.auc, color: C.memory, name: "memory, ours" },
      ],
    };
  });
  const lo = Math.floor(Math.min(...rows.flatMap((r) => r.dots.map((d) => d.x))) / 5) * 5;

  const boot: DotRow[] = web.bootstrap.auc.map((b) => ({
    label: b.run.replace(/_s2020$/, "").replace(/_/g, " "),
    dots: [{ x: b.auc!, color: b.run.includes("nomem") ? C.nomem : C.memory, name: "frame AUC" }],
    interval: { low: b.low, high: b.high, color: b.run.includes("nomem") ? C.nomem : C.memory },
  }));
  const bootLo = Math.floor(Math.min(...boot.map((b) => b.interval!.low)) / 5) * 5;

  const seeds = [...new Set(web.seeds.map((s) => s.seed))].sort();
  const seedRows: DotRow[] = seeds.map((seed) => ({
    label: `seed ${seed}`,
    dots: web.seeds.filter((s) => s.seed === seed).map((s) => ({ x: s.auc, color: s.memory ? C.memory : C.nomem,
      name: s.memory ? "memory" : "no memory" })),
  }));

  return (
    <Screen id="results" index="04" title="How close to the paper"
      claim={<>Trained for 2 epochs, the re-implementation lands {n.paperGapMin} to {n.paperGapMax} points below
        the published AUCs. The memory model wins most comparisons, but by less than the spread between random
        seeds.</>}>
      <div className="row g-3">
        <div className="col-xl-7">
          <Reveal>
            <Panel title="Frame-level AUC, ours against the paper" src="results/summary.csv · Park et al. 2020, Table 1">
              <Legend items={[{ color: C.memory, label: "memory" }, { color: C.nomem, label: "no memory" },
                { color: C.paper, label: "hollow = paper", box: true }]} />
              <DotPlot rows={rows} domain={[lo, 100]} ticks={Array.from({ length: (100 - lo) / 5 + 1 }, (_, i) => lo + 5 * i)} />
            </Panel>
          </Reveal>
        </div>
        <div className="col-xl-5">
          <Reveal delay={0.08}>
            <Panel title="Three seeds, Ped2 prediction, 2 epochs" src="results/ablations/A8.csv"
              note={<>Across seeds the memory gain ranges from {n.seedGainMin} to {n.seedGainMax} points, with the
                same data and code: one seed cannot settle the memory question.</>}>
              <Legend items={[{ color: C.memory, label: "memory" }, { color: C.nomem, label: "no memory" }]} />
              <DotPlot rows={seedRows} domain={[85, 100]} ticks={[85, 90, 95, 100]} labelWidth={110} rowHeight={30} />
            </Panel>
          </Reveal>
        </div>
        <div className="col-12 detail">
          <Reveal>
            <Panel title="How sure is each number? 95 % video bootstrap" src="results/analysis/bootstrap_auc.csv"
              note={<>Resampling whole test videos ({n.bootResamples} times) gives intervals several points wide;
                {" "}{n.bootSignificant} of {n.bootPairs} memory-versus-no-memory gaps exclude zero.</>}>
              <DotPlot rows={boot} domain={[bootLo, 100]} ticks={Array.from({ length: (100 - bootLo) / 5 + 1 }, (_, i) => bootLo + 5 * i)}
                labelWidth={200} rowHeight={26} />
            </Panel>
          </Reveal>
        </div>
        <div className="col-12">
          <Verdict tag="Takeaway">The pipeline reproduces the paper's ordering on most configurations, not its absolute
            numbers: training here is 2 to 20 epochs where the paper trains far longer, and the test sets are small
            enough that a single video moves the AUC by points.</Verdict>
        </div>
      </div>
    </Screen>
  );
}
