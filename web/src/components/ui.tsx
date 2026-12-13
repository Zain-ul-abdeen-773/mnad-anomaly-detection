import { motion, useReducedMotion } from "framer-motion";
import { createContext, useContext, type ReactNode } from "react";
import type { Stream, WebData } from "../lib/types";

// ------------------------------------------------------------------ data context
export interface AppData { web: WebData; streams: Record<string, Stream> }
export const DataContext = createContext<AppData | null>(null);
export function useData(): AppData {
  const value = useContext(DataContext);
  if (!value) throw new Error("data not loaded");
  return value;
}
export const PresentContext = createContext(false);
export const usePresent = () => useContext(PresentContext);

// ------------------------------------------------------------------ layout
export function Screen({ id, index, title, claim, children }:
  { id: string; index: string; title: string; claim: ReactNode; children: ReactNode }) {
  return (
    <section className="screen" id={id} aria-labelledby={`${id}-title`}>
      <header className="screen-head">
        <div className="idx">{index}</div>
        <h2 id={`${id}-title`}>{title}</h2>
        <p className="claim">{claim}</p>
      </header>
      {children}
    </section>
  );
}

/** Fades and lifts its content into place the first time it scrolls into view. */
export function Reveal({ children, delay = 0, className }: { children: ReactNode; delay?: number; className?: string }) {
  const reduce = useReducedMotion();
  return (
    <motion.div className={className}
      initial={reduce ? false : { opacity: 0, y: 14 }}
      whileInView={{ opacity: 1, y: 0 }}
      viewport={{ once: true, margin: "-60px" }}
      transition={{ duration: 0.45, ease: [0.2, 0.7, 0.2, 1], delay }}>
      {children}
    </motion.div>
  );
}

export function Panel({ title, aside, children, note, src, className = "" }:
  { title?: ReactNode; aside?: ReactNode; children: ReactNode; note?: ReactNode; src?: string; className?: string }) {
  return (
    <div className={`panel ${className}`}>
      {(title || aside) && <div className="panel-head"><h3>{title}</h3>{aside}</div>}
      {children}
      {note && <p className="note">{note}</p>}
      {src && <div className="src detail">source: {src}</div>}
    </div>
  );
}

export function Kpi({ label, value, unit, sub }: { label: string; value: ReactNode; unit?: string; sub?: ReactNode }) {
  return (
    <div className="kpi">
      <div className="label">{label}</div>
      <div className="value">{value}{unit && <small>{unit}</small>}</div>
      {sub && <div className="sub">{sub}</div>}
    </div>
  );
}

export function Verdict({ tag, children }: { tag: string; children: ReactNode }) {
  return <p className="verdict"><b>{tag}</b>{children}</p>;
}

export function Seg<T extends string | number>({ options, value, onChange, label }:
  { options: { value: T; label: ReactNode }[]; value: T; onChange: (v: T) => void; label: string }) {
  return (
    <div className="seg" role="group" aria-label={label}>
      {options.map((o) => (
        <button key={String(o.value)} type="button" className={o.value === value ? "on" : ""}
          aria-pressed={o.value === value} onClick={() => onChange(o.value)}>{o.label}</button>
      ))}
    </div>
  );
}

// ------------------------------------------------------------------ chart helpers
export const C = { memory: "#257de0", nomem: "#f47230", aqua: "#00b894", violet: "#6a4ce2", paper: "#8a8a8a",
  red: "#e5484d", amber: "#e8a33d", grid: "#232a32", axis: "#3a434d", tick: "#66707c", ink: "#dde2e8" };

export const axisProps = { stroke: C.axis, tick: { fill: C.tick, fontSize: 11 }, tickLine: false } as const;

export function Legend({ items }: { items: { color: string; label: string; box?: boolean; dash?: boolean }[] }) {
  return (
    <div className="chart-legend">
      {items.map((i) => (
        <span key={i.label}>
          <i className={i.box ? "box" : ""} style={{ background: i.dash ? `repeating-linear-gradient(90deg, ${i.color} 0 4px, transparent 4px 7px)` : i.color }} />
          {i.label}
        </span>
      ))}
    </div>
  );
}

interface TipPayload { name?: string; value?: number | string | (number | string)[]; color?: string; dataKey?: string | number }
export function Tip({ active, payload, label, unit = "", title }:
  { active?: boolean; payload?: TipPayload[]; label?: string | number; unit?: string; title?: (l: string | number | undefined) => string }) {
  if (!active || !payload?.length) return null;
  return (
    <div className="tip">
      <div className="h">{title ? title(label) : label}</div>
      {payload.filter((p) => p.value !== null && p.value !== undefined).map((p) => (
        <div className="row" key={String(p.dataKey) + p.name}>
          <span style={{ color: p.color }}>{p.name}</span>
          <span>{Array.isArray(p.value) ? p.value.map((v) => fmt(v)).join(" – ") : fmt(p.value)}{unit}</span>
        </div>
      ))}
    </div>
  );
}

export const fmt = (v: unknown, digits = 2) => (typeof v === "number" ? v.toFixed(digits) : String(v ?? "–"));
