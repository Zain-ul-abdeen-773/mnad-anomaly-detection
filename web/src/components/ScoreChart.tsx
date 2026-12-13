import { useEffect, useRef, useState } from "react";
import { useTheme } from "../lib/theme";

export type AlertSpan = [number, number, number]; // first frame above threshold, frame raised, last frame (video frame indices)

interface Props {
  scores: (number | null)[];          // per video frame; null where not scored (warm-up, not reached yet)
  frames: number;                     // length of the time axis
  threshold: number;
  alerts: AlertSpan[];
  truth?: number[];                   // ground truth per frame (1 = abnormal)
  cursor?: number | null;             // current frame
  upcoming?: (number | null)[];       // the not-yet-played part, drawn faint (replay)
  fps?: number;
  onSeek?: (frame: number) => void;
  height?: number;
  label: string;
}

/** Score over time with the threshold, alert spans and the ground truth. Sized to its container. */
export function ScoreChart({ scores, frames, threshold, alerts, truth, cursor, upcoming, fps, onSeek, height = 220, label }: Props) {
  const { c } = useTheme();
  const box = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(640);
  useEffect(() => {
    if (!box.current) return;
    const observer = new ResizeObserver(([entry]) => setWidth(Math.max(260, entry.contentRect.width)));
    observer.observe(box.current);
    return () => observer.disconnect();
  }, []);

  const pad = { l: 36, r: 16, t: 10, b: truth ? 40 : 26 };
  const plotW = width - pad.l - pad.r, plotH = height - pad.t - pad.b;
  const x = (i: number) => pad.l + (frames <= 1 ? 0 : (i / (frames - 1)) * plotW);
  const y = (v: number) => pad.t + (1 - Math.max(0, Math.min(1, v))) * plotH;
  const path = (values: (number | null)[]) => {
    let d = "", pen = false;
    values.forEach((v, i) => {
      if (v === null || v === undefined) { pen = false; return; }
      d += `${pen ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`;
      pen = true;
    });
    return d;
  };
  const runs: [number, number][] = [];
  truth?.forEach((v, i) => {
    if (v && (i === 0 || !truth[i - 1])) runs.push([i, i]);
    if (v) runs[runs.length - 1][1] = i;
  });
  const ticks = (() => {
    if (!fps) return [] as number[];
    const seconds = frames / fps;
    const step = seconds > 60 ? 10 : seconds > 20 ? 5 : seconds > 8 ? 2 : 1;
    const out: number[] = [];
    for (let s = 0; s <= seconds; s += step) out.push(s);
    return out;
  })();

  return (
    <div ref={box} style={{ width: "100%" }}>
      <svg width={width} height={height} role="img" aria-label={label} style={{ display: "block", cursor: onSeek ? "pointer" : undefined }}
        onClick={onSeek ? (e) => {
          const r = (e.currentTarget as SVGSVGElement).getBoundingClientRect();
          const f = Math.round(((e.clientX - r.left - pad.l) / plotW) * (frames - 1));
          onSeek(Math.max(0, Math.min(frames - 1, f)));
        } : undefined}>
        {[0, 0.5, 1].map((v) => (
          <g key={v}>
            <line x1={pad.l} x2={width - pad.r} y1={y(v)} y2={y(v)} stroke={c.grid} />
            <text x={pad.l - 8} y={y(v) + 4} fill={c.tick} fontSize={11} textAnchor="end">{v}</text>
          </g>
        ))}
        {alerts.map(([a, b, e]) => (
          <g key={`a${a}`}>
            <rect x={x(a)} y={pad.t} width={Math.max(2, x(e) - x(a))} height={plotH} fill={c.alert} opacity={0.12} />
            <line x1={x(b)} x2={x(b)} y1={pad.t} y2={pad.t + plotH} stroke={c.alert} strokeWidth={1.5} />
          </g>
        ))}
        <line x1={pad.l} x2={width - pad.r} y1={y(threshold)} y2={y(threshold)} stroke={c.threshold} strokeDasharray="5 4" strokeWidth={1.5} />
        {upcoming && <path d={path(upcoming)} fill="none" stroke={c.muted} strokeWidth={1.5} />}
        <path d={path(scores)} fill="none" stroke={c.memory} strokeWidth={2} strokeLinejoin="round" />
        {cursor !== null && cursor !== undefined && (
          <line x1={x(cursor)} x2={x(cursor)} y1={pad.t} y2={pad.t + plotH} stroke={c.ink} strokeWidth={1} opacity={0.6} />
        )}
        {truth && (
          <g>
            <rect x={pad.l} y={height - 26} width={plotW} height={6} rx={3} fill={c.grid} />
            {runs.map(([s, e]) => <rect key={`t${s}`} x={x(s)} y={height - 26} width={Math.max(2, x(e) - x(s))} height={6} rx={3} fill={c.truth} />)}
            <text x={pad.l - 8} y={height - 20} fill={c.tick} fontSize={10} textAnchor="end">truth</text>
          </g>
        )}
        {ticks.map((s) => (
          <text key={s} x={x(s * (fps ?? 1))} y={height - 6} fill={c.tick} fontSize={11}
            textAnchor={x(s * (fps ?? 1)) > width - pad.r - 12 ? "end" : "middle"}>{s}s</text>
        ))}
      </svg>
    </div>
  );
}
