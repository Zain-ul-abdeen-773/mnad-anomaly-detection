import { useState } from "react";
import { Link } from "react-router-dom";
import { PageHead } from "../components/ui";
import { useWeb } from "../lib/data";
import { IMAGE, REPO } from "../lib/links";

const LAYERS = [
  { t: "Build and check", items: ["GitHub Actions on every push", "Tests, lint, security audit", "Pipeline definition in sync", "Docker image built and smoke-tested"] },
  { t: "Store and version", items: ["Data: pinned sources, content hashes", "Models: GitHub Releases with SHA-256", "API image: GitHub Container Registry", "Site and ONNX models: GitHub Pages"] },
  { t: "Run", items: ["In the browser: ONNX Runtime Web (WebGPU or WebAssembly)", "On a server: FastAPI job API, PyTorch on CPU or GPU", "Offline: Gradio console and command-line tools"] },
];

const WORKFLOWS: Record<string, string> = {
  ci: "Lint, CPU tests on Python 3.10 and 3.11, site tests and build, pipeline in sync",
  pages: "Test and build this site, add the models and the previous site, publish",
  api: "Build the API image, score a clip over HTTP, push it to the registry",
  models: "Download every production model release, verify its SHA-256 and run it",
  "data-sources": "Check every pinned dataset source is still online and unchanged",
  security: "CodeQL, dependency review and a dependency audit",
  release: "Source release notes for version tags",
};

export default function System() {
  const web = useWeb();
  const [showAll, setShowAll] = useState(false);
  const models = web.registry.models.filter((m) => showAll || m.stage !== "archived");
  const archived = web.registry.models.filter((m) => m.stage === "archived").length;
  const workflows = web.registry.workflows.filter((w) => w in WORKFLOWS);

  return (
    <>
      <PageHead title="System"
        lead={<>How the data and models are versioned, where the model runs, and what is checked automatically. {web.registry.runs} training
          runs, {web.registry.stages} pipeline stages and {web.registry.models.length} registered model versions, all traceable to pinned data.</>} />

      <section className="section pt-0">
        <div className="container">
          <h2 className="section-title">Architecture</h2>
          <p className="section-lead">Everything is hosted on GitHub: no paid server is needed to use the trained models.</p>
          <div className="row g-3">
            {LAYERS.map((l, i) => (
              <div className="col-md-4" key={l.t}>
                <div className="card h-100"><div className="card-body">
                  <div className="small text-secondary mono mb-1">{i + 1}</div>
                  <h3 className="h6">{l.t}</h3>
                  <ul className="small text-secondary ps-3 mb-0 d-grid gap-1">{l.items.map((x) => <li key={x}>{x}</li>)}</ul>
                </div></div>
              </div>
            ))}
          </div>
        </div>
      </section>

      <section className="section">
        <div className="container">
          <h2 className="section-title">Running the model</h2>
          <div className="row g-4">
            <div className="col-lg-6 prose">
              <h3 className="h6">In the browser</h3>
              <p className="text-secondary">
                The <Link to="/demo">demo</Link> downloads the exported model (ONNX, 63 MB, cached after the first visit) and
                runs it on the visitor's device: WebGPU where the browser supports it, otherwise WebAssembly on the CPU. The
                test clips reproduce the scores computed in Python on the same pixels, and the page shows the difference.
              </p>
              <h3 className="h6">On a server</h3>
              <p className="text-secondary mb-0">
                The scoring API is a FastAPI service in a Docker image, rebuilt and smoke-tested on every change. On start-up it
                downloads the production models from their releases and refuses any file whose SHA-256 differs from the
                registry. Clips are scored as background jobs with progress, and results include alert crops and an annotated
                video. The free container hosts checked for this project either need a paid plan or offer too little memory
                for PyTorch, so the image is meant to run on any machine with Docker, for example during a demonstration.
              </p>
            </div>
            <div className="col-lg-6">
              <div className="card"><div className="card-body d-grid gap-3">
                <div><div className="small-caps mb-1">Run the API</div><pre className="cmd">docker run -p 7860:7860 {IMAGE}</pre></div>
                <div><div className="small-caps mb-1">or from the source</div><pre className="cmd">{"pip install -r requirements-serve.txt\nuvicorn serve.app:app --port 7860"}</pre></div>
                <div><div className="small-caps mb-1">Offline console (Gradio)</div><pre className="cmd">python -m demo.app</pre></div>
                <p className="small text-secondary m-0">Then open the demo, choose <b>Scoring server</b> and connect to http://localhost:7860.</p>
              </div></div>
            </div>
          </div>
        </div>
      </section>

      <section className="section">
        <div className="container">
          <div className="d-flex flex-wrap justify-content-between align-items-end gap-2 mb-3">
            <div><h2 className="section-title">Model registry</h2>
              <p className="text-secondary m-0">Version = epochs.seed offset.patch. A model is served only if its file matches the SHA-256 recorded here.</p></div>
            <button type="button" className="btn btn-sm btn-outline-secondary" onClick={() => setShowAll((s) => !s)}>
              {showAll ? "Hide archived" : `Show ${archived} archived`}</button>
          </div>
          <div className="card"><div className="card-body">
            <div className="table-wrap">
              <table className="table">
                <thead><tr><th>Model</th><th>Version</th><th>Stage</th><th className="r">Frame AUC</th><th>Checkpoint SHA-256</th><th>Release</th></tr></thead>
                <tbody>
                  {models.map((m) => (
                    <tr key={m.name + m.version}>
                      <td className="mono small">{m.name}</td><td className="mono small">{m.version}</td>
                      <td><span className={`badge-stage ${m.stage}`}>{m.stage}</span></td>
                      <td className="r">{m.auc.toFixed(2)} %</td>
                      <td className="hash" title={m.sha256}>{m.sha256.slice(0, 12)}…</td>
                      <td>{m.release ? <a href={m.release} target="_blank" rel="noreferrer">Download</a> : <span className="text-secondary">–</span>}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="small text-secondary mt-2">Source: models/registry.yaml</div>
          </div></div>
        </div>
      </section>

      <section className="section">
        <div className="container">
          <div className="row g-4">
            <div className="col-lg-7">
              <h2 className="section-title">Automated checks</h2>
              <p className="text-secondary">Live status of the GitHub Actions workflows.</p>
              <div className="card"><div className="card-body">
                <div className="table-wrap"><table className="table">
                  <tbody>{workflows.map((w) => (
                    <tr key={w}>
                      <td className="mono small" style={{ width: 120 }}>{w}</td>
                      <td className="text-secondary small">{WORKFLOWS[w]}</td>
                      <td className="text-end"><a href={`${REPO}/actions/workflows/${w}.yml`} target="_blank" rel="noreferrer">
                        <img src={`${REPO}/actions/workflows/${w}.yml/badge.svg`} alt={`${w} workflow status`} height={20} loading="lazy" /></a></td>
                    </tr>
                  ))}</tbody>
                </table></div>
              </div></div>
            </div>
            <div className="col-lg-5">
              <h2 className="section-title">Data versions</h2>
              <p className="text-secondary">A content hash over every frame; each model records the hash it was trained on.</p>
              <div className="card mb-4"><div className="card-body">
                <table className="table"><tbody>
                  {web.registry.data.map((d) => (
                    <tr key={d.name}><td>{web.datasets[d.name as "ped2"]?.label ?? d.name}</td><td className="mono small">v{d.version}</td>
                      <td className="hash" title={d.content_sha256}>{d.content_sha256.slice(0, 12)}…</td></tr>
                  ))}
                </tbody></table>
              </div></div>
              <h2 className="section-title">Not done, and why</h2>
              <div className="card"><div className="card-body">
                <table className="table"><tbody>
                  {web.not_run.map(([what, why]) => <tr key={what}><td>{what}</td><td className="text-secondary">{why}</td></tr>)}
                </tbody></table>
              </div></div>
            </div>
          </div>
        </div>
      </section>
    </>
  );
}
