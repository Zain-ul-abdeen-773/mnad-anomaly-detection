import { Link } from "react-router-dom";
import { Stat } from "../../components/ui";
import { useWeb } from "../../lib/data";
import { SectionHead } from "../Analysis";

const DS = { ped2: "UCSD Ped2", avenue: "CUHK Avenue" } as const;
const VAR = { pred: "Prediction", recon: "Reconstruction" } as const;

export default function Summary() {
  const web = useWeb();
  const n = web.numbers;
  const head = (dataset: string, variant: string, epochs: number, memory: boolean) =>
    web.headline.find((r) => r.dataset === dataset && r.variant === variant && r.epochs === epochs && r.memory === memory);
  const ped = head("ped2", "pred", 20, true), avenue = head("avenue", "pred", 2, true);
  const configs = [...new Set(web.headline.map((r) => `${r.dataset}|${r.variant}|${r.epochs}`))];
  const findings = [
    { to: "accuracy", t: <>Trained for 2 epochs, the re-implementation lands {n.paperGapMin} to {n.paperGapMax} points of frame AUC below the paper.</> },
    { to: "accuracy", t: <>Across {n.seedCount} random seeds the memory's gain on Ped2 ranges from {n.seedGainMin} to {n.seedGainMax} points: one run cannot show that the memory helps.</> },
    ...(n.sixtyMemEnd ? [{ to: "training", t: <>Trained for 60 epochs, as the paper does, the no-memory model reaches {n.sixtyNomemEnd} on Ped2 (paper 94.3) and the memory model {n.sixtyMemEnd} (paper 97.0): at the paper's schedule the memory adds nothing here.</> }] : []),
    { to: "memory", t: <>With the paper's settings two of the ten memory items take most of the reads; the busiest takes {n.usePaperBusiest} %.</> },
    { to: "robustness", t: <>Under synthetic camera faults the memory model loses more than its no-memory twin in {n.robustMemWorseCells} of {n.robustCells} conditions.</> },
    { to: "streaming", t: <>At the default alert setting the streaming system catches {n.opPedDefaultDetected} of {n.opPedEvents} Ped2 events and {n.opAvenueDefaultDetected} of {n.opAvenueEvents} Avenue events, with no false alarm on either.</> },
  ];

  return (
    <>
      <SectionHead title="Summary"
        lead="The headline numbers and what they mean. Every value is read from the project's recorded runs, and each section links to the evidence." />
      <div className="row g-3 mb-4">
        {ped && <div className="col-6 col-xl-3"><Stat label="Ped2 frame AUC" value={ped.auc.toFixed(2)} unit="%" detail={<>memory, 20 epochs · paper {ped.paper.toFixed(1)}</>} /></div>}
        {avenue && <div className="col-6 col-xl-3"><Stat label="Avenue frame AUC" value={avenue.auc.toFixed(2)} unit="%" detail={<>memory, 2 epochs · paper {avenue.paper.toFixed(1)}</>} /></div>}
        <div className="col-6 col-xl-3"><Stat label="Median alert delay" value={n.latPedMedian} unit="s" detail="Ped2, detected events" /></div>
        <div className="col-6 col-xl-3"><Stat label="Streaming speed" value={n.fpsEndToEnd} unit="fps" detail="whole pipeline, laptop GPU" /></div>
      </div>

      <div className="card mb-4"><div className="card-body">
        <h3 className="h6 mb-3">Frame-level AUC (%) against the paper</h3>
        <div className="table-wrap">
          <table className="table">
            <thead><tr><th className="d-md-none">Run</th><th className="d-none d-md-table-cell">Dataset</th><th className="d-none d-md-table-cell">Model</th><th className="r d-none d-md-table-cell">Epochs</th>
              <th className="r">No memory</th><th className="r">Memory</th>
              <th className="r">Gain</th><th className="r d-none d-md-table-cell">Paper, no memory</th><th className="r d-none d-md-table-cell">Paper, memory</th></tr></thead>
            <tbody>
              {configs.map((key) => {
                const [d, v, e] = key.split("|");
                const mem = head(d, v, Number(e), true), no = head(d, v, Number(e), false);
                if (!mem || !no) return null;
                const gain = mem.auc - no.auc;
                return (
                  <tr key={key}>
                    <td className="d-md-none">{DS[d as "ped2"]} {VAR[v as "pred"].toLowerCase()}, {e} ep.
                      <span className="d-block small text-secondary">paper {no.paper.toFixed(1)} / {mem.paper.toFixed(1)}</span></td>
                    <td className="d-none d-md-table-cell">{DS[d as "ped2"]}</td><td className="d-none d-md-table-cell">{VAR[v as "pred"]}</td><td className="r d-none d-md-table-cell">{e}</td>
                    <td className="r">{no.auc.toFixed(2)}</td><td className="r">{mem.auc.toFixed(2)}</td>
                    <td className="r" style={{ color: gain < 0 ? "var(--alert)" : undefined }}>{gain >= 0 ? "+" : "−"}{Math.abs(gain).toFixed(2)}</td>
                    <td className="r text-secondary d-none d-md-table-cell">{no.paper.toFixed(1)}</td><td className="r text-secondary d-none d-md-table-cell">{mem.paper.toFixed(1)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <div className="small text-secondary mt-2">Paper: Park et al., CVPR 2020, Table 1, trained for 60 epochs. Source: results/summary.csv</div>
      </div></div>

      <h3 className="h5 mb-3">Main findings</h3>
      <ol className="d-grid gap-2 ps-3">
        {findings.map((f, i) => (
          <li key={i}>{f.t} <Link to={`/analysis/${f.to}`} className="text-nowrap">Evidence →</Link></li>
        ))}
      </ol>
    </>
  );
}
