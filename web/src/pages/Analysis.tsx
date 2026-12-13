import type { ComponentType } from "react";
import { Link, Navigate, NavLink, useParams } from "react-router-dom";
import { Icon } from "../components/ui";
import Accuracy from "./analysis/Accuracy";
import Data from "./analysis/Data";
import Figures from "./analysis/Figures";
import Memory from "./analysis/Memory";
import Robustness from "./analysis/Robustness";
import Streaming from "./analysis/Streaming";
import Summary from "./analysis/Summary";
import Training from "./analysis/Training";

export const SECTIONS: { id: string; title: string; group: string; C: ComponentType }[] = [
  { id: "summary", title: "Summary", group: "Overview", C: Summary },
  { id: "data", title: "Data", group: "Model", C: Data },
  { id: "accuracy", title: "Accuracy", group: "Model", C: Accuracy },
  { id: "training", title: "Training length", group: "Model", C: Training },
  { id: "memory", title: "The memory", group: "Model", C: Memory },
  { id: "robustness", title: "Robustness", group: "Model", C: Robustness },
  { id: "streaming", title: "Streaming alerts", group: "System", C: Streaming },
  { id: "figures", title: "Figures", group: "System", C: Figures },
];

export default function Analysis() {
  const { section } = useParams();
  const index = SECTIONS.findIndex((s) => s.id === section);
  if (index < 0) return <Navigate to="/analysis/summary" replace />;
  const current = SECTIONS[index];
  const prev = SECTIONS[index - 1], next = SECTIONS[index + 1];
  const groups = [...new Set(SECTIONS.map((s) => s.group))];

  return (
    <div className="container">
      <div className="analysis-layout pt-4">
        <nav className="side-nav" aria-label="Analysis sections">
          {groups.map((g) => (
            <div key={g}>
              <div className="group">{g}</div>
              {SECTIONS.filter((s) => s.group === g).map((s) => <NavLink key={s.id} to={`/analysis/${s.id}`}>{s.title}</NavLink>)}
            </div>
          ))}
        </nav>
        <article className="analysis-section" key={current.id}>
          <current.C />
          <div className="d-flex justify-content-between gap-3 mt-5 pt-3 border-top">
            {prev ? <Link to={`/analysis/${prev.id}`} className="text-decoration-none small">← {prev.title}</Link> : <span />}
            {next && <Link to={`/analysis/${next.id}`} className="text-decoration-none small d-inline-flex align-items-center gap-1">
              {next.title} <Icon name="arrow" size={14} /></Link>}
          </div>
        </article>
      </div>
    </div>
  );
}

export function SectionHead({ title, lead }: { title: string; lead: React.ReactNode }) {
  return (
    <header className="mb-4">
      <h2>{title}</h2>
      <p className="text-secondary m-0" style={{ maxWidth: "72ch" }}>{lead}</p>
    </header>
  );
}
