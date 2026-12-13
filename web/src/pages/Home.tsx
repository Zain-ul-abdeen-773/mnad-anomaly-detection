import { useState } from "react";
import { Link } from "react-router-dom";
import { Icon, Reveal, Seg } from "../components/ui";
import { REPO } from "../lib/links";
import type { DatasetKey } from "../lib/types";

const STEPS = [
  { t: "Learn what normal looks like", d: "The model is trained only on footage in which nothing unusual happens: people walking past one fixed camera." },
  { t: "Predict every next frame", d: "From the last four frames it predicts the fifth, helped by a small memory of ten learnt patterns of normal motion and appearance." },
  { t: "Alert when prediction keeps failing", d: "A cyclist, a cart or someone running is predicted badly. If that lasts half a second, the system raises an alert and marks where." },
];

const EXPLORE = [
  { to: "/demo", t: "Demo", d: "Run the trained model on a test clip or on a video of your own, in the browser or on the scoring server." },
  { to: "/analysis", t: "Analysis", d: "Accuracy against the paper, what the memory contributes, robustness to camera faults, and streaming behaviour." },
  { to: "/method", t: "Method", d: "The network, the anomaly score and the alert rule, step by step and with the equations." },
  { to: "/system", t: "System", d: "How the data and models are versioned, how the API is served, and what runs automatically on every change." },
];

export default function Home() {
  const [cam, setCam] = useState<DatasetKey>("ped2");
  return (
    <>
      <section className="hero">
        <div className="container">
          <div className="row g-4 g-lg-5 align-items-center">
            <div className="col-lg-6">
              <h1>Spotting the unusual in surveillance video</h1>
              <p className="lead mb-4">
                A model that learns what normal looks like for one camera, predicts every next frame, and raises an
                alert when its predictions keep failing. It re-implements MNAD (Park et al., CVPR 2020) and adds a
                streaming alert layer that works one frame at a time.
              </p>
              <div className="d-flex flex-wrap gap-2">
                <Link to="/demo" className="btn btn-primary px-3">Run the demo</Link>
                <Link to="/analysis" className="btn btn-outline-secondary px-3">Read the analysis</Link>
              </div>
            </div>
            <div className="col-lg-6">
              <div className="hero-media">
                <img src={`media/feed_${cam}.gif`} width={640} height={480}
                  alt={`Recorded ${cam === "ped2" ? "UCSD Ped2" : "CUHK Avenue"} test footage with the model's score and alert boxes`} />
              </div>
              <div className="d-flex flex-wrap justify-content-between align-items-center gap-2 mt-2">
                <span className="hero-caption m-0">Recorded test footage, scored frame by frame. A red box marks an alert.</span>
                <Seg label="Camera" value={cam} onChange={setCam}
                  options={[{ value: "ped2", label: "Ped2" }, { value: "avenue", label: "Avenue" }]} />
              </div>
            </div>
          </div>
        </div>
      </section>

      <section className="section">
        <div className="container">
          <h2 className="section-title">How it works</h2>
          <p className="section-lead">Three ideas, each explained in full on the <Link to="/method">method page</Link>.</p>
          <div className="row g-4 steps">
            {STEPS.map((s, i) => (
              <div className="col-md-4" key={s.t}>
                <Reveal delay={0.05 * i}>
                  <div className="step">
                    <div className="n">0{i + 1}</div>
                    <h3>{s.t}</h3>
                    <p>{s.d}</p>
                  </div>
                </Reveal>
              </div>
            ))}
          </div>
        </div>
      </section>

      <section className="section">
        <div className="container">
          <h2 className="section-title">Explore the project</h2>
          <p className="section-lead">Every number on this site is generated from the project's recorded runs.</p>
          <div className="row g-3">
            {EXPLORE.map((e, i) => (
              <div className="col-sm-6 col-lg-3" key={e.to}>
                <Reveal delay={0.04 * i} className="h-100">
                  <Link to={e.to} className="link-card">
                    <h3>{e.t}<span className="arrow"><Icon name="arrow" size={16} /></span></h3>
                    <p>{e.d}</p>
                  </Link>
                </Reveal>
              </div>
            ))}
          </div>
        </div>
      </section>

      <section className="section">
        <div className="container">
          <div className="row g-4">
            <div className="col-lg-7"><div className="prose">
              <h2 className="section-title">About this project</h2>
              <p className="text-secondary">
                A semester project for AI-441 Computer Vision. The network was re-implemented from the paper, trained on
                two public benchmarks (UCSD Ped2 and CUHK Avenue) and evaluated with the paper's protocol, then
                extended into a system that could watch a live camera: calibrated scores, alerts that need no future
                frames, versioned data and models, and a scoring service.
              </p>
              <p className="text-secondary mb-0">
                It was built and tested on recorded benchmark footage only. No live camera or edge device was
                available, so those parts are described as untested rather than measured.
              </p>
            </div></div>
            <div className="col-lg-5">
              <div className="card"><div className="card-body">
                <h3 className="h6 mb-3">Documents and code</h3>
                <div className="d-grid gap-2">
                  <a className="btn btn-outline-secondary text-start d-flex justify-content-between align-items-center" href="downloads/MNAD-SA_report.pdf">
                    Project report (PDF)<Icon name="download" size={16} /></a>
                  <a className="btn btn-outline-secondary text-start d-flex justify-content-between align-items-center" href="downloads/viva_prep_guidebook.pdf">
                    Viva preparation guide (PDF)<Icon name="download" size={16} /></a>
                  <a className="btn btn-outline-secondary text-start d-flex justify-content-between align-items-center" href={REPO} target="_blank" rel="noreferrer">
                    Source code on GitHub<Icon name="github" size={16} /></a>
                </div>
              </div></div>
            </div>
          </div>
        </div>
      </section>
    </>
  );
}
