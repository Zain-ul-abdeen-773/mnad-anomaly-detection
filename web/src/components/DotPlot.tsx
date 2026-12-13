import { useEffect, useRef, useState } from "react";
import { useTheme } from "../lib/theme";

export interface Dot { x: number; color: string; name: string; hollow?: boolean }
export interface DotRow { label: string; sub?: string; dots: Dot[]; interval?: { low: number; high: number; color: string } }

/** Horizontal dot plot: one row per item, x is a percentage. Hollow dots are references (the paper). */
export function DotPlot({ rows, domain, ticks, unit = "%", rowHeight = 36, labelWidth = 170, label }:
  { rows: DotRow[]; domain: [number, number]; ticks: number[]; unit?: string; rowHeight?: number; labelWidth?: number; label: string }) {
  const { c } = useTheme();
  const [hover, setHover] = useState<{ row: number; dot: number } | null>(null);
  const box = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(720);
  useEffect(() => {
    if (!box.current) return;
    const seen = new ResizeObserver(([e]) => setWidth(Math.max(280, Math.round(e.contentRect.width))));
    seen.observe(box.current);
    return () => seen.disconnect();
  }, []);
  // narrow screens: put each label above its row instead of beside it
  const compact = width < 560 && labelWidth >= 150;
  const lw = compact ? 6 : Math.min(labelWidth, Math.round(width * 0.4));
  const rh = compact ? rowHeight + 18 : rowHeight;
  const right = 14, top = 6, bottom = 26;
  const height = top + rows.length * rh + bottom;
  const x = (v: number) => lw + ((v - domain[0]) / (domain[1] - domain[0])) * (width - lw - right);

  return (
    <div ref={box} style={{ position: "relative" }}>
      <svg width={width} height={height} role="img" aria-label={label} style={{ display: "block" }}>
        {ticks.map((t) => (
          <g key={t}>
            <line x1={x(t)} x2={x(t)} y1={top} y2={height - bottom} stroke={c.grid} />
            <text x={x(t)} y={height - 8} fill={c.tick} fontSize={11} textAnchor="middle">{t}</text>
          </g>
        ))}
        {rows.map((row, r) => {
          const y = top + r * rh + rh / 2 + (compact ? 8 : 0);
          const xs = row.dots.map((d) => x(d.x));
          return (
            <g key={row.label + r}>
              {compact
                ? <text x={0} y={y - 13} fill={c.ink} fontSize={12.5}>{row.label}{row.sub ? <tspan fill={c.tick}>{` · ${row.sub}`}</tspan> : null}</text>
                : <>
                    <text x={0} y={y + (row.sub ? -3 : 4)} fill={c.ink} fontSize={13}>{row.label}</text>
                    {row.sub && <text x={0} y={y + 13} fill={c.tick} fontSize={11.5}>{row.sub}</text>}
                  </>}
              {row.interval && <line x1={x(row.interval.low)} x2={x(row.interval.high)} y1={y} y2={y} stroke={row.interval.color}
                strokeWidth={2.5} strokeLinecap="round" opacity={0.5} />}
              {!row.interval && xs.length > 1 && <line x1={Math.min(...xs)} x2={Math.max(...xs)} y1={y} y2={y} stroke={c.muted} strokeWidth={2} />}
              {row.dots.map((d, i) => (
                <circle key={d.name} cx={x(d.x)} cy={y} r={hover?.row === r && hover.dot === i ? 7 : 5.5}
                  fill={d.hollow ? c.surface : d.color} stroke={d.hollow ? d.color : c.surface} strokeWidth={2} />
              ))}
              {row.dots.map((d, i) => (
                <rect key={`hit-${d.name}`} x={x(d.x) - 10} y={y - 12} width={20} height={24} fill="transparent"
                  onMouseEnter={() => setHover({ row: r, dot: i })} onMouseLeave={() => setHover(null)}
                  onTouchStart={() => setHover({ row: r, dot: i })} />
              ))}
            </g>
          );
        })}
      </svg>
      {hover && (() => {
        const row = rows[hover.row], d = row.dots[hover.dot];
        const left = Math.min(Math.max(x(d.x), 90), width - 90);
        return (
          <div className="chart-tip" style={{ position: "absolute", pointerEvents: "none", left, top: top + hover.row * rh + (compact ? 8 : 0) - 6,
            transform: "translate(-50%, -100%)", whiteSpace: "nowrap" }}>
            <div className="h">{row.label}{row.sub ? ` · ${row.sub}` : ""}</div>
            <div className="row-i"><span style={{ color: d.color }}>{d.name}</span><span>{d.x.toFixed(2)}{unit}</span></div>
            {row.interval && <div className="row-i"><span>95 % interval</span><span>{row.interval.low.toFixed(1)} – {row.interval.high.toFixed(1)}</span></div>}
          </div>
        );
      })()}
    </div>
  );
}
