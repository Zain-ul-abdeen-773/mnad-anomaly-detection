import { Link } from "react-router-dom";
import { PageHead, Reveal } from "../components/ui";

const NETWORK = [
  { t: "Input", d: "The four previous frames, resized to 256 × 256 and stacked." },
  { t: "Encoder", d: "A U-Net encoder turns each position of the image into a 512-dimensional query." },
  { t: "Memory read", d: "Each query is compared with ten learnt items (cosine similarity, softmax) and paired with a weighted mix of them." },
  { t: "Decoder", d: "Predicts the next frame from the queries and what the memory returned." },
  { t: "Two signals", d: "How well the frame was predicted (PSNR) and how far its queries sit from their nearest item." },
];

const ALERT = [
  { t: "Calibrate", d: "Bounds for both signals and the alert threshold come from two normal training videos, never from test video." },
  { t: "Score", d: "Each frame gets a score in [0, 1] as soon as it arrives; no future frame is needed." },
  { t: "Smooth", d: "An exponential moving average (α = 0.3) removes single-frame spikes without looking ahead." },
  { t: "Persist", d: "An alert is raised when the score stays above the threshold for k = round(0.5 s × fps) frames." },
  { t: "Release and locate", d: "The alert ends below 80 % of the threshold. Its box surrounds the largest prediction error." },
];

const DEVIATIONS: [string, string, string][] = [
  ["Similarity in the memory", "dot product", "cosine, as in the official code"],
  ["Compactness and separateness losses", "sums of L2 distances", "mean squared error and a triplet loss (margin 1), as in the official code"],
  ["Training length", "60 epochs", "2 epochs for every configuration, 20 and 60 for Ped2 prediction"],
  ["Checkpoint", "not stated", "the last epoch of the fixed schedule, never chosen by test AUC"],
  ["Scoring", "min-max over each whole test video", "same for the benchmark; for streaming, fixed bounds from normal training video"],
];

export default function Method() {
  return (
    <>
      <PageHead title="Method"
        lead="A frame predictor with a small memory of normal patterns, followed by a calibrated, causal alert rule. Each step runs one frame at a time, as it would on a live camera." />
      <section className="section pt-0">
        <div className="container">
          <h2 className="section-title">The network</h2>
          <p className="section-lead">MNAD, the memory-guided network of Park et al. (CVPR 2020), in its prediction variant.</p>
          <div className="pipeline">
            {NETWORK.map((s, i) => (
              <Reveal key={s.t} delay={0.04 * i}><div className="stage h-100"><div className="n">{i + 1}</div><h3>{s.t}</h3><p>{s.d}</p></div></Reveal>
            ))}
          </div>
          <div className="row g-4 mt-2">
            <div className="col-lg-6 prose">
              <p>
                Training uses only normal footage. Besides the prediction loss, two memory losses shape the items: a
                compactness loss pulls each query towards its nearest item, and a separateness loss pushes it away from
                the second nearest, so the items become distinct prototypes of normal appearance and motion.
              </p>
              <p className="mb-0">
                At test time the paper keeps updating the memory on frames that look normal. The benchmark evaluation
                follows that rule; the streaming system and the in-browser demo read the memory without updating it.
              </p>
            </div>
            <div className="col-lg-6">
              <pre className="eq">{`read     w_ij = softmax_j( cos(q_i, m_j) / τ ),  τ = 1
         q̂_i  = Σ_j w_ij m_j
loss     L = L_pred + λc L_compact + λs L_separate
         λc = λs = 0.1
optim.   Adam, lr 2e-4, batch 4, cosine schedule`}</pre>
            </div>
          </div>
        </div>
      </section>

      <section className="section">
        <div className="container">
          <h2 className="section-title">The anomaly score</h2>
          <div className="row g-4">
            <div className="col-lg-6 prose">
              <p>
                A frame that looks like nothing seen in training is predicted badly, so its PSNR drops, and its queries
                sit far from every memory item. The score combines both, after mapping each to [0, 1].
              </p>
              <p className="mb-0">
                The paper normalises over each whole test video, which needs the video's future. A camera cannot wait
                for that, so the streaming system uses fixed bounds measured on normal training video instead. The cost
                of that choice is measured on the <Link to="/analysis/streaming">streaming analysis</Link>.
              </p>
            </div>
            <div className="col-lg-6">
              <pre className="eq">{`S_t = λ (1 − g(PSNR_t)) + (1 − λ) g(D_t),   λ = 0.6

benchmark   g = min-max over the whole test video
streaming   g = (x − low) / (high − low), clipped to [0, 1]
            low, high from normal training video`}</pre>
            </div>
          </div>
        </div>
      </section>

      <section className="section">
        <div className="container">
          <h2 className="section-title">From score to alert</h2>
          <p className="section-lead">The streaming layer added by this project. You can change its threshold and persistence in the <Link to="/demo/replay">replay</Link>.</p>
          <div className="pipeline">
            {ALERT.map((s, i) => (
              <Reveal key={s.t} delay={0.04 * i}><div className="stage h-100"><div className="n">{i + 1}</div><h3>{s.t}</h3><p>{s.d}</p></div></Reveal>
            ))}
          </div>
        </div>
      </section>

      <section className="section">
        <div className="container">
          <h2 className="section-title">Where this differs from the paper</h2>
          <p className="section-lead">Where the paper and its official code disagree, the code is followed. The report lists every point.</p>
          <div className="card"><div className="card-body">
            <div className="table-wrap">
              <table className="table">
                <thead><tr><th>Item</th><th>Paper</th><th>This project</th></tr></thead>
                <tbody>{DEVIATIONS.map(([a, b, c]) => <tr key={a}><td>{a}</td><td className="text-secondary">{b}</td><td>{c}</td></tr>)}</tbody>
              </table>
            </div>
          </div></div>
        </div>
      </section>
    </>
  );
}
