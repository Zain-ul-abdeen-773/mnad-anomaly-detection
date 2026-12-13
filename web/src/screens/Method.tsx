import { AnimatePresence, motion } from "framer-motion";
import { useEffect, useState } from "react";
import { Panel, Reveal, Screen, usePresent } from "../components/ui";

const STEPS = [
  { k: "input", t: "4 past frames", d: "256 × 256, stacked", long: "The model sees the four previous frames of the clip and must predict the fifth." },
  { k: "encode", t: "Encoder", d: "U-Net, 512-d queries", long: "Each position of the image becomes a 512-dimensional query vector describing local appearance and motion." },
  { k: "memory", t: "Memory, 10 items", d: "read: softmax(q·m / τ)", long: "Each query is matched against ten learnt prototypes of normal appearance and replaced by a weighted mix of them. Training pulls queries towards one item (compactness) and away from the second-best (separateness)." },
  { k: "decode", t: "Decoder", d: "query + memory read", long: "The decoder predicts the next frame from the queries and what the memory returned. A frame that resembles nothing normal is predicted badly." },
  { k: "psnr", t: "PSNR, distance", d: "prediction error, query-to-item", long: "Two signals per frame: how well the frame was predicted (PSNR) and how far its queries are from their nearest memory item." },
  { k: "score", t: "Calibrated score", d: "S = λ(1−g(PSNR)) + (1−λ)g(D)", long: "Both signals are mapped to [0, 1] with bounds learnt from normal training video, so the score needs no future frames. λ = 0.6 for prediction." },
  { k: "ema", t: "Smoothing", d: "EMA, α = 0.3", long: "A causal moving average removes single-frame spikes without looking ahead." },
  { k: "alert", t: "Persistence", d: "k frames above threshold", long: "An alert is raised only when the score stays above a normal-calibrated threshold for k consecutive frames (0.5 s) and is released at 80 % of it. The box comes from the largest prediction error." },
];

export default function Method() {
  const present = usePresent();
  const [step, setStep] = useState(0);
  const [auto, setAuto] = useState(true);
  useEffect(() => {
    if (!auto) return;
    const t = setInterval(() => setStep((s) => (s + 1) % STEPS.length), present ? 2600 : 2200);
    return () => clearInterval(t);
  }, [auto, present]);

  return (
    <Screen id="method" index="03" title="From pixels to an alert"
      claim={<>A frame predictor with a small memory of normal patterns, followed by a calibrated, causal alert
        rule. Every step below runs one frame at a time, as it would on a live camera.</>}>
      <Reveal>
        <div className="flow" onMouseLeave={() => setAuto(true)}>
          {STEPS.map((s, i) => (
            <button key={s.k} type="button" className={`node text-start ${i === step ? "on" : ""}`}
              onMouseEnter={() => { setAuto(false); setStep(i); }} onFocus={() => { setAuto(false); setStep(i); }}
              aria-pressed={i === step}>
              <span className="label">{String(i + 1).padStart(2, "0")}</span>
              <div className="t">{s.t}</div>
              <div className="d mono" style={{ fontSize: 11.5 }}>{s.d}</div>
              {i === step && <motion.span layoutId="flow-bar" className="position-absolute bottom-0 start-0 end-0"
                style={{ height: 2, background: "var(--amber)" }} />}
            </button>
          ))}
        </div>
      </Reveal>
      <div className="row g-3 mt-1">
        <div className="col-lg-7">
          <Panel title={<>Step {step + 1}: {STEPS[step].t}</>} aside={<span className="label">{auto ? "auto" : "manual"}</span>}>
            <AnimatePresence mode="wait">
              <motion.p key={step} className="m-0" style={{ fontSize: present ? 18 : 15, minHeight: 72 }}
                initial={{ opacity: 0, x: 10 }} animate={{ opacity: 1, x: 0 }} exit={{ opacity: 0, x: -10 }}
                transition={{ duration: 0.25 }}>
                {STEPS[step].long}
              </motion.p>
            </AnimatePresence>
          </Panel>
        </div>
        <div className="col-lg-5 detail">
          <Panel title="The equations, as implemented">
            <div className="eq">{`read:   w_ij = softmax_j( q_i · m_j / τ )
        q̂_i  = Σ_j w_ij m_j
loss:   L = L_pred + λc·L_compact + λs·L_separate
        λc = λs = 0.1, τ = 1  (prediction model)
score:  S = λ(1 − g(PSNR)) + (1 − λ)·g(D)
        g = min-max over normal calibration video
alert:  EMA(S) ≥ θ for k = round(0.5 s × fps) frames`}</div>
          </Panel>
        </div>
      </div>
    </Screen>
  );
}
