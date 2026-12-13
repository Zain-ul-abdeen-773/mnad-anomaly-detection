import { motion } from "framer-motion";
import { useEffect, useRef, useState } from "react";

export interface Dot { x: number; color: string; name: string; hollow?: boolean }
export interface DotRow { label: string; sub?: string; dots: Dot[]; interval?: { low: number; high: number; color: string } }

/** Horizontal dot plot: one row per item, x is a percentage. Hollow dots are references (the paper). */
export function DotPlot({ rows, domain, ticks, unit = "%", rowHeight = 34, labelWidth = 170 }:
  { rows: DotRow[]; domain: [number, number]; ticks: number[]; unit?: string; rowHeight?: number; labelWidth?: number }) {
  const [hover, setHover] = useState<{ row: number; dot: number } | null>(null);
  const box = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(760);       // drawn at the container's pixel width: text stays 12 px
  useEffect(() => {
    if (!box.current) return;
    const seen = new ResizeObserver(([e]) => setWidth(Math.max(320, Math.round(e.contentRect.width))));
    seen.observe(box.current);
    return () => seen.disconnect();
  }, []);
  const right = 18, top = 8, bottom = 26;
  const height = top + rows.length * rowHeight + bottom;
  const x = (v: number) => labelWidth + ((v - domain[0]) / (domain[1] - domain[0])) * (width - labelWidth - right);

  return (
    <div ref={box} style={{ position: "relative" }}>
      <svg viewBox={`0 0 ${width} ${height}`} width={width} height={height} role="img" aria-label="dot plot" style={{ display: "block" }}>
        {ticks.map((t) => (
          <g key={t}>
            <line x1={x(t)} x2={x(t)} y1={top} y2={height - bottom} stroke="#232a32" />
            <text x={x(t)} y={height - 8} fill="#66707c" fontSize="11" textAnchor="middle" fontFamily="var(--mono)">{t}</text>
          </g>
        ))}
        {rows.map((row, r) => {
          const y = top + r * rowHeight + rowHeight / 2;
          const xs = row.dots.map((d) => x(d.x));
          return (
            <g key={row.label + r}>
              <text x={0} y={y - (row.sub ? 3 : -4)} fill="#dde2e8" fontSize="12.5">{row.label}</text>
              {row.sub && <text x={0} y={y + 12} fill="#66707c" fontSize="11" fontFamily="var(--mono)">{row.sub}</text>}
              {row.interval && (
                <motion.line x1={x(row.interval.low)} x2={x(row.interval.high)} y1={y} y2={y} stroke={row.interval.color}
                  strokeWidth={2} strokeLinecap="round"
                  initial={{ opacity: 0 }} whileInView={{ opacity: 0.55 }} viewport={{ once: true }}
                  transition={{ duration: 0.6, delay: 0.05 * r }} />
              )}
              {!row.interval && xs.length > 1 && (
                <line x1={Math.min(...xs)} x2={Math.max(...xs)} y1={y} y2={y} stroke="#2f3842" strokeWidth={2} />
              )}
              {row.dots.map((d, i) => (
                <motion.circle key={d.name} cx={x(d.x)} cy={y} r={hover?.row === r && hover.dot === i ? 7 : 5.5}
                  fill={d.hollow ? "#13171c" : d.color} stroke={d.hollow ? d.color : "#13171c"} strokeWidth={2}
                  initial={{ opacity: 0, scale: 0.4 }} whileInView={{ opacity: 1, scale: 1 }} viewport={{ once: true }}
                  transition={{ duration: 0.35, delay: 0.05 * r + 0.04 * i }}
                  onMouseEnter={() => setHover({ row: r, dot: i })} onMouseLeave={() => setHover(null)}
                  style={{ cursor: "default" }} />
              ))}
              {/* wide invisible hit targets */}
              {row.dots.map((d, i) => (
                <rect key={`hit-${d.name}`} x={x(d.x) - 9} y={y - 11} width={18} height={22} fill="transparent"
                  onMouseEnter={() => setHover({ row: r, dot: i })} onMouseLeave={() => setHover(null)} />
              ))}
            </g>
          );
        })}
      </svg>
      {hover && (() => {
        const row = rows[hover.row], d = row.dots[hover.dot];
        return (
          <div className="tip" style={{ position: "absolute", pointerEvents: "none",
            left: `${(x(d.x) / width) * 100}%`, top: top + hover.row * rowHeight - 30, transform: "translate(-50%, -100%)" }}>
            <div className="h">{row.label}{row.sub ? ` · ${row.sub}` : ""}</div>
            <div className="row"><span style={{ color: d.color }}>{d.name}</span><span>{d.x.toFixed(2)}{unit}</span></div>
            {row.interval && <div className="row"><span>95 % interval</span><span>{row.interval.low.toFixed(1)} – {row.interval.high.toFixed(1)}</span></div>}
          </div>
        );
      })()}
    </div>
  );
}
