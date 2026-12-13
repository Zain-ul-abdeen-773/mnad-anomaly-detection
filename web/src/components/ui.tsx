import { motion, useReducedMotion } from "framer-motion";
import type { ReactNode } from "react";

export function PageHead({ title, lead, children }: { title: ReactNode; lead?: ReactNode; children?: ReactNode }) {
  return (
    <header className="page-head container">
      <h1>{title}</h1>
      {lead && <p className="lead">{lead}</p>}
      {children}
    </header>
  );
}

/** Fades content in the first time it scrolls into view. */
export function Reveal({ children, delay = 0, className }: { children: ReactNode; delay?: number; className?: string }) {
  const reduce = useReducedMotion();
  return (
    <motion.div className={className} initial={reduce ? false : { opacity: 0, y: 8 }} whileInView={{ opacity: 1, y: 0 }}
      viewport={{ once: true, margin: "-40px" }} transition={{ duration: 0.35, ease: "easeOut", delay }}>
      {children}
    </motion.div>
  );
}

/** A chart or table with its title, an optional control, a caption and the file it comes from. */
export function Figure({ title, sub, controls, caption, source, children, className = "" }:
  { title: ReactNode; sub?: ReactNode; controls?: ReactNode; caption?: ReactNode; source?: string; children: ReactNode; className?: string }) {
  return (
    <div className={`card figure-card ${className}`}>
      <div className="card-body">
        <div className="figure-head">
          <div><h3>{title}</h3>{sub && <p className="sub">{sub}</p>}</div>
          {controls}
        </div>
        {children}
        {caption && <p className="caption">{caption}</p>}
        {source && <div className="source">Source: {source}</div>}
      </div>
    </div>
  );
}

export function Stat({ label, value, unit, detail }: { label: string; value: ReactNode; unit?: string; detail?: ReactNode }) {
  return (
    <div className="card stat">
      <div className="k">{label}</div>
      <div className="v">{value}{unit && <small>{unit}</small>}</div>
      {detail && <div className="d">{detail}</div>}
    </div>
  );
}

export function Finding({ title = "Finding", negative, children }: { title?: string; negative?: boolean; children: ReactNode }) {
  return <p className={`finding ${negative ? "negative" : ""}`}><b>{title}</b>{children}</p>;
}

export function Seg<T extends string | number>({ options, value, onChange, label }:
  { options: { value: T; label: ReactNode }[]; value: T; onChange: (v: T) => void; label: string }) {
  return (
    <div className="seg" role="group" aria-label={label}>
      {options.map((o) => (
        <button key={String(o.value)} type="button" aria-pressed={o.value === value} onClick={() => onChange(o.value)}>{o.label}</button>
      ))}
    </div>
  );
}

export function Legend({ items }: { items: { color: string; label: string; kind?: "line" | "dash" | "box" | "ring" }[] }) {
  return (
    <div className="legend">
      {items.map((i) => (
        <span key={i.label}>
          <i className={i.kind === "box" ? "box" : i.kind === "ring" ? "ring" : ""}
            style={i.kind === "dash" ? { background: `repeating-linear-gradient(90deg, ${i.color} 0 5px, transparent 5px 8px)` }
              : i.kind === "ring" ? { borderColor: i.color } : { background: i.color }} />
          {i.label}
        </span>
      ))}
    </div>
  );
}

interface TipPayload { name?: string; value?: number | string | (number | string)[]; color?: string; dataKey?: string | number }
export function Tip({ active, payload, label, unit = "", title, digits = 2 }:
  { active?: boolean; payload?: TipPayload[]; label?: string | number; unit?: string; digits?: number;
    title?: (l: string | number | undefined) => string }) {
  if (!active || !payload?.length) return null;
  return (
    <div className="chart-tip">
      <div className="h">{title ? title(label) : label}</div>
      {payload.filter((p) => p.value !== null && p.value !== undefined).map((p) => (
        <div className="row-i" key={String(p.dataKey) + p.name}>
          <span style={{ color: p.color }}>{p.name}</span>
          <span>{Array.isArray(p.value) ? p.value.map((v) => fmt(v, digits)).join(" – ") : fmt(p.value, digits)}{unit}</span>
        </div>
      ))}
    </div>
  );
}

export const fmt = (v: unknown, digits = 2) => (typeof v === "number" ? v.toFixed(digits) : String(v ?? "–"));

export function Icon({ name, size = 18 }: { name: "sun" | "moon" | "github" | "menu" | "close" | "arrow" | "download"; size?: number }) {
  const common = { width: size, height: size, viewBox: "0 0 24 24", fill: "none", stroke: "currentColor", strokeWidth: 1.8,
    strokeLinecap: "round" as const, strokeLinejoin: "round" as const, "aria-hidden": true };
  switch (name) {
    case "sun": return <svg {...common}><circle cx="12" cy="12" r="4" /><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4" /></svg>;
    case "moon": return <svg {...common}><path d="M20 14.5A8 8 0 0 1 9.5 4a8 8 0 1 0 10.5 10.5Z" /></svg>;
    case "menu": return <svg {...common}><path d="M4 7h16M4 12h16M4 17h16" /></svg>;
    case "close": return <svg {...common}><path d="M6 6l12 12M18 6 6 18" /></svg>;
    case "arrow": return <svg {...common}><path d="M5 12h14M13 6l6 6-6 6" /></svg>;
    case "download": return <svg {...common}><path d="M12 4v11M7 10l5 5 5-5M5 20h14" /></svg>;
    case "github": return <svg width={size} height={size} viewBox="0 0 16 16" fill="currentColor" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0 0 16 8c0-4.42-3.58-8-8-8Z" /></svg>;
  }
}
