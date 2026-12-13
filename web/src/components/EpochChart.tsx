import { CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { useWeb } from "../lib/data";
import { useAxis, useTheme } from "../lib/theme";
import { Legend, Tip } from "./ui";

/** A10: AUC of every saved checkpoint, for each training schedule that was run. */
export function EpochChart() {
  const web = useWeb();
  const { c } = useTheme();
  const axis = useAxis();
  const RUNS = [
    { run: "ped2_pred_mem_e20_s2020", name: "memory, 20-epoch schedule", color: c.memory, dash: undefined },
    { run: "ped2_pred_nomem_e20_s2020", name: "no memory, 20-epoch schedule", color: c.nomem, dash: undefined },
    { run: "ped2_pred_mem_e60_s2020", name: "memory, 60-epoch schedule", color: c.memory, dash: "6 4" },
    { run: "ped2_pred_nomem_e60_s2020", name: "no memory, 60-epoch schedule", color: c.nomem, dash: "6 4" },
  ];
  const curves = web.training.auc_vs_epoch;
  const runs = RUNS.filter((r) => curves[r.run]?.length);
  const epochs = [...new Set(runs.flatMap((r) => curves[r.run].map((p) => p.epoch)))].sort((a, b) => a - b);
  const data = epochs.map((epoch) => {
    const row: Record<string, number> = { epoch };
    for (const r of runs) {
      const point = curves[r.run].find((p) => p.epoch === epoch);
      if (point) row[r.run] = point.auc;
    }
    return row;
  });
  const last = epochs[epochs.length - 1] ?? 20;
  const ticks = [1, 2, 3, 5, 10, 20, 30, 60].filter((t) => t <= last);
  const paper = (memory: boolean) => web.headline.find((h) => h.dataset === "ped2" && h.variant === "pred" && h.memory === memory)?.paper;
  const low = Math.floor(Math.min(...data.flatMap((d) => runs.map((r) => d[r.run] ?? 100))) / 5) * 5;

  return (
    <>
      <Legend items={[...runs.map((r) => ({ color: r.color, label: r.name, kind: r.dash ? "dash" as const : "line" as const })),
        { color: c.paper, label: "paper, 60 epochs", kind: "dash" }]} />
      <div style={{ height: 300 }}>
        <ResponsiveContainer>
          <LineChart data={data} margin={{ top: 8, right: 16, left: -8, bottom: 0 }}>
            <CartesianGrid vertical={false} stroke={c.grid} />
            <XAxis dataKey="epoch" type="number" scale="log" domain={[1, last]} ticks={ticks} {...axis} allowDataOverflow />
            <YAxis {...axis} domain={[low, 100]} ticks={Array.from({ length: (100 - low) / 5 + 1 }, (_, i) => low + 5 * i)} width={40} />
            <Tooltip content={<Tip unit=" %" title={(e) => `Epoch ${e}`} />} />
            {[true, false].map((memory) => {
              const value = paper(memory);
              return value === undefined ? null : (
                <ReferenceLine key={String(memory)} y={value} stroke={c.paper} strokeDasharray="3 4"
                  label={{ value: `paper ${memory ? "memory" : "no memory"} ${value.toFixed(1)}`, position: "insideBottomLeft", fill: c.tick, fontSize: 11 }} />
              );
            })}
            {runs.map((r) => (
              <Line key={r.run} dataKey={r.run} name={r.name} stroke={r.color} strokeWidth={2} strokeDasharray={r.dash}
                connectNulls dot={{ r: 3, fill: r.color, stroke: c.surface, strokeWidth: 1.5 }} isAnimationActive={false} />
            ))}
          </LineChart>
        </ResponsiveContainer>
      </div>
    </>
  );
}
