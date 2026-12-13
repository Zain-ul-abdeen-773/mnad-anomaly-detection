import { motion } from "framer-motion";
import { useState } from "react";
import { Panel, Reveal, Screen, useData } from "../components/ui";

const REPO = "https://github.com/Zain-ul-abdeen-773/mnad-anomaly-detection";
const LINEAGE = [
  { t: "Sources", d: "data/sources.yaml", x: "URL, size and SHA-256 of every archive" },
  { t: "Ingest", d: "scripts/ingest.py", x: "verify, extract, convert, count, manifest" },
  { t: "Pipeline", d: "dvc.yaml", x: "train, evaluate, calibrate, report; dvc.lock pins every hash" },
  { t: "Registry", d: "models/registry.yaml", x: "version, stage, data hash, metrics" },
  { t: "Release", d: "GitHub Releases", x: "model, calibration, ONNX, model card" },
  { t: "Serve", d: "serve/ · Docker", x: "downloads, verifies SHA-256, scores clips" },
];
const WORKFLOW_TEXT: Record<string, string> = {
  ci: "lint, CPU tests, pipeline in sync", api: "build image, score over HTTP, deploy",
  models: "download releases, verify, run", "data-sources": "sources online and unchanged",
  security: "CodeQL, dependency audit", train: "GPU runner: repro, register, PR", release: "source releases",
  pages: "build and publish this site",
};

export default function Operations() {
  const { web } = useData();
  const [showAll, setShowAll] = useState(false);
  const models = web.registry.models.filter((m) => showAll || m.stage !== "archived");
  const archived = web.registry.models.filter((m) => m.stage === "archived").length;

  return (
    <Screen id="ops" index="09" title="How it is built, versioned and shipped"
      claim={<>Every number on this site traces back to pinned data, a versioned model and a recorded run.
        {" "}{web.registry.runs} training runs, {web.registry.stages} pipeline stages, {web.registry.models.length} registered model
        versions, {web.registry.workflows.length} automated workflows.</>}>
      <Reveal>
        <div className="flow mb-3" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(150px, 1fr))" }}>
          {LINEAGE.map((s, i) => (
            <motion.div key={s.t} className="node" initial={{ opacity: 0, x: -10 }} whileInView={{ opacity: 1, x: 0 }}
              viewport={{ once: true }} transition={{ delay: 0.08 * i, duration: 0.35 }}>
              <span className="label">{String(i + 1).padStart(2, "0")} → </span>
              <div className="t">{s.t}</div>
              <div className="d mono" style={{ fontSize: 11 }}>{s.d}</div>
              <div className="d">{s.x}</div>
            </motion.div>
          ))}
        </div>
      </Reveal>
      <div className="row g-3">
        <div className="col-xl-8">
          <Reveal>
            <Panel title="Model registry" src="models/registry.yaml"
              aside={<button type="button" className="btn-ctl" onClick={() => setShowAll((s) => !s)}>
                {showAll ? "hide archived" : `show ${archived} archived`}</button>}>
              <div style={{ maxHeight: showAll ? 420 : undefined, overflowY: "auto" }}>
                <table className="dtable">
                  <thead><tr><th>Model</th><th>Version</th><th>Stage</th><th className="r">AUC %</th><th>Checkpoint</th><th>Release</th></tr></thead>
                  <tbody>
                    {models.map((m) => (
                      <tr key={m.name + m.version}>
                        <td className="mono" style={{ fontSize: 12.5 }}>{m.name}</td>
                        <td className="mono">{m.version}</td>
                        <td><span className={`tag ${m.stage === "production" ? "prod" : m.stage === "candidate" ? "cand" : ""}`}>{m.stage}</span></td>
                        <td className="r">{m.auc.toFixed(2)}</td>
                        <td className="hash" title={m.sha256}>{m.sha256.slice(0, 12)}</td>
                        <td>{m.release ? <a href={m.release} target="_blank" rel="noreferrer">download</a> : <span className="faint">–</span>}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p className="note">Version = epochs.seed-offset.patch. A model is served only if its downloaded file matches
                the SHA-256 recorded here.</p>
            </Panel>
          </Reveal>
        </div>
        <div className="col-xl-4">
          <Reveal delay={0.06}>
            <Panel title="Data versions" src="data/registry.yaml · data/manifests/">
              <table className="dtable"><tbody>
                {web.registry.data.map((d) => (
                  <tr key={d.name}><td>{web.datasets[d.name as "ped2"].label}</td><td className="mono">v{d.version}</td>
                    <td className="hash" title={d.content_sha256}>{d.content_sha256.slice(0, 12)}</td></tr>
                ))}
              </tbody></table>
              <p className="note">Content hash over every frame. The production models record the hash they were trained on.</p>
            </Panel>
          </Reveal>
        </div>
        <div className="col-xl-7">
          <Reveal>
            <Panel title="Automated workflows" src=".github/workflows/">
              <table className="dtable"><tbody>
                {web.registry.workflows.map((w) => (
                  <tr key={w}>
                    <td className="mono" style={{ width: 130 }}>{w}</td>
                    <td className="muted">{WORKFLOW_TEXT[w] ?? ""}</td>
                    <td className="text-end"><a href={`${REPO}/actions/workflows/${w}.yml`} target="_blank" rel="noreferrer">
                      <img src={`${REPO}/actions/workflows/${w}.yml/badge.svg`} alt={`${w} status`} height={20} loading="lazy" /></a></td>
                  </tr>
                ))}
              </tbody></table>
            </Panel>
          </Reveal>
        </div>
        <div className="col-xl-5">
          <Reveal delay={0.06}>
            <Panel title="Not run, and why">
              <table className="dtable"><tbody>
                {web.not_run.map(([what, why]) => <tr key={what}><td>{what}</td><td className="muted">{why}</td></tr>)}
              </tbody></table>
            </Panel>
          </Reveal>
          <Reveal delay={0.1}>
            <div className="panel mt-3">
              <div className="label mb-2">Documents and backups</div>
              <div className="d-flex flex-column gap-1" style={{ fontSize: 14 }}>
                <a href="downloads/MNAD-SA_report.pdf">Report (PDF)</a>
                <a href="downloads/viva_prep_guidebook.pdf">Viva guidebook (PDF)</a>
                <a href="legacy/">Previous results site</a>
                <a href={REPO} target="_blank" rel="noreferrer">Source code</a>
                <span className="muted">Operations console (Gradio), local: <span className="mono">python -m demo.app</span></span>
              </div>
            </div>
          </Reveal>
        </div>
      </div>
      <p className="faint mono mt-4" style={{ fontSize: 11.5 }}>data generated {web.generated} from commit {web.commit}</p>
    </Screen>
  );
}
