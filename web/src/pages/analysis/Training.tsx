import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { EpochChart } from "../../components/EpochChart";
import { Figure, Finding, Legend, Stat, Tip } from "../../components/ui";
import { useWeb } from "../../lib/data";
import { useAxis, useTheme } from "../../lib/theme";
import { SectionHead } from "../Analysis";

/** "2.2 below" or "0.5 above" from a gap defined as paper minus ours. */
function versus(gap: string | undefined) {
  const g = Number((gap ?? "").replace("\u2212", "-"));
  return Number.isFinite(g) ? `${Math.abs(g).toFixed(1)} ${g > 0 ? "below" : "above"}` : "";
}

export default function Training() {
  const web = useWeb();
  const { c } = useTheme();
  const axis = useAxis();
  const n = web.numbers;
  const long = Boolean(n.sixtyMemEnd);
  const mem = web.training.loss.ped2_pred_mem_e20_s2020 ?? [], nomem = web.training.loss.ped2_pred_nomem_e20_s2020 ?? [];
  const loss = mem.map((r, i) => ({ epoch: r.epoch, memory: r.reconstruction, nomem: nomem[i]?.reconstruction }));

  return (
    <>
      <SectionHead title="Training length"
        lead="How the test AUC changes as training goes on. Every saved checkpoint of the Ped2 prediction runs was evaluated, for a 20-epoch and, where run, the paper's 60-epoch schedule. The learning rate follows a cosine curve over the whole schedule, so the same epoch number means a different learning rate in each." />
      {long && (
        <div className="row g-3 mb-3">
          <div className="col-6 col-xl-3"><Stat label="Memory, epoch 60" value={n.sixtyMemEnd} unit="%" detail={<>paper 97.0 · {versus(n.sixtyGapToPaperMem)}</>} /></div>
          <div className="col-6 col-xl-3"><Stat label="No memory, epoch 60" value={n.sixtyNomemEnd} unit="%" detail={<>paper 94.3 · {versus(n.sixtyGapToPaperNomem)}</>} /></div>
          <div className="col-6 col-xl-3"><Stat label="Memory gain at 60" value={n.sixtyGainEnd} unit="pts" detail="one seed" /></div>
          <div className="col-6 col-xl-3"><Stat label="Memory ahead" value={`${n.sixtyMemWins} / ${n.sixtyCheckpoints}`} detail="checkpoints of the 60-epoch runs" /></div>
        </div>
      )}
      <div className="row g-3">
        <div className="col-12">
          <Figure title="Test AUC of every saved checkpoint" sub="Ped2 prediction, seed 2020, frame AUC (%), log-scaled epochs" source="results/ablations/A10/*/auc_vs_epoch.csv">
            <EpochChart />
          </Figure>
        </div>
        <div className="col-12">
          {long ? (
            <Finding>With the paper's 60-epoch schedule the no-memory model ends at {n.sixtyNomemEnd}, {versus(n.sixtyGapToPaperNomem)} the
              paper, and the memory model at {n.sixtyMemEnd}, {versus(n.sixtyGapToPaperMem)} it. The memory model is ahead at only
              {" "}{n.sixtyMemWins} of {n.sixtyCheckpoints} checkpoints: it swings widely while the learning rate is high and
              catches up only as the rate decays. These are single runs with one seed, and seeds alone move the AUC by several points.</Finding>
          ) : (
            <Finding>Under the 20-epoch schedule the no-memory model improves almost steadily, while the memory model
              swings between {n.epochTwoOfTwentyMem} and {n.epochFiveMem} and ends below it. The 60-epoch runs are in progress.</Finding>
          )}
        </div>
        <div className="col-12">
          <Figure title="Training loss, 20-epoch runs" sub="Prediction loss (mean squared error), mean of each epoch's logged steps, log scale" source="results/ped2_pred_*_e20_s2020/train_log.csv">
            <Legend items={[{ color: c.memory, label: "memory" }, { color: c.nomem, label: "no memory" }]} />
            <div style={{ height: 240 }}>
              <ResponsiveContainer>
                <LineChart data={loss} margin={{ top: 6, right: 12, left: 0, bottom: 0 }}>
                  <CartesianGrid vertical={false} stroke={c.grid} />
                  <XAxis dataKey="epoch" type="number" domain={["dataMin", "dataMax"]} ticks={[1, 5, 10, 15, 20]} {...axis} />
                  <YAxis {...axis} scale="log" domain={["auto", "auto"]} width={58} tickFormatter={(v: number) => v.toPrecision(1)} />
                  <Tooltip content={<Tip digits={5} title={(l) => `Epoch ${l}`} />} />
                  <Line dataKey="memory" name="memory" stroke={c.memory} dot={{ r: 2.5 }} strokeWidth={2} isAnimationActive={false} />
                  <Line dataKey="nomem" name="no memory" stroke={c.nomem} dot={{ r: 2.5 }} strokeWidth={2} isAnimationActive={false} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </Figure>
        </div>
      </div>
    </>
  );
}
