import { AnimatePresence, motion } from "framer-motion";
import { useCallback, useEffect, useRef, useState } from "react";
import { CartesianGrid, Line, LineChart, ReferenceArea, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { C, Panel, Reveal, Screen, Seg, Tip, axisProps, useData } from "../components/ui";
import { absolute, apiBase, health, setApiBase, status, submit, type Health, type JobResult, type JobStatus } from "../lib/api";

type Conn = { state: "none" } | { state: "checking" } | { state: "up"; health: Health } | { state: "down"; error: string };

export default function TryIt() {
  const { web } = useData();
  const sample = web.samples[0];
  const [base, setBase] = useState(apiBase());
  const [draft, setDraft] = useState(base);
  const [conn, setConn] = useState<Conn>(base ? { state: "checking" } : { state: "none" });
  const [model, setModel] = useState("mnad-ped2-pred-mem");
  const [file, setFile] = useState<File | null>(null);
  const [job, setJob] = useState<JobStatus | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const poll = useRef<number | null>(null);

  const check = useCallback(async (url: string) => {
    if (!url) { setConn({ state: "none" }); return; }
    setConn({ state: "checking" });
    try { setConn({ state: "up", health: await health(url, AbortSignal.timeout(12000)) }); }
    catch (e) { setConn({ state: "down", error: (e as Error).message }); }
  }, []);
  useEffect(() => { void check(base); }, [base, check]);
  useEffect(() => () => { if (poll.current) clearTimeout(poll.current); }, []);

  const follow = useCallback((id: string) => {
    const step = async () => {
      try {
        const s = await status(id, base);
        setJob(s);
        if (s.status === "done" || s.status === "error") { setBusy(false); return; }
      } catch (e) { setError((e as Error).message); setBusy(false); return; }
      poll.current = window.setTimeout(step, 1200);
    };
    void step();
  }, [base]);

  const run = async (useSample: boolean) => {
    setError(null); setJob(null); setBusy(true);
    try {
      let blob: Blob, name: string;
      if (useSample) {
        const r = await fetch(sample.file);
        if (!r.ok) throw new Error(`could not load the sample clip (${r.status})`);
        blob = await r.blob(); name = sample.file.split("/").pop()!;
      } else {
        if (!file) throw new Error("choose a clip first");
        blob = file; name = file.name;
      }
      const id = await submit(blob, name, useSample ? sample.model : model, 99.5, 0.5, base);
      setJob({ job: id, status: "queued", stage: "queued", done: 0, total: null, queued_ahead: 0 });
      follow(id);
    } catch (e) { setError((e as Error).message); setBusy(false); }
  };

  const progress = job?.total ? Math.min(100, (100 * job.done) / job.total) : job?.status === "done" ? 100 : 0;

  return (
    <Screen id="try" index="08" title="Send a clip to the deployed model"
      claim={<>The production models run behind an HTTP API on a CPU server. Send the sample clip, or a short
        clip of your own, and get the score of every frame, the alerts and their boxes back.</>}>
      <div className="row g-3">
        <div className="col-lg-4">
          <Reveal>
            <Panel title="Connection" aside={<span className="d-flex align-items-center gap-2 mono" style={{ fontSize: 12 }}>
              <span className={`dot ${conn.state === "up" ? (conn.health.status === "ok" ? "ok" : "warn") : conn.state === "down" ? "bad" : ""}`} />
              {conn.state === "up" ? conn.health.status : conn.state === "checking" ? "checking" : conn.state === "down" ? "offline" : "not set"}
            </span>}>
              <form className="d-flex gap-2" onSubmit={(e) => { e.preventDefault(); setApiBase(draft); setBase(draft.replace(/\/$/, "")); }}>
                <input className="field flex-grow-1" value={draft} onChange={(e) => setDraft(e.target.value)}
                  placeholder="https://<space>.hf.space" aria-label="API address" spellCheck={false} />
                <button className="btn-ctl" type="submit">use</button>
              </form>
              {conn.state === "up" && <p className="note mono">{conn.health.models.length} models · {conn.health.device} · queue {conn.health.queue}</p>}
              {conn.state === "down" && <p className="note">Not reachable: {conn.error}. A free Space sleeps when idle; the first request can take a minute to wake it.</p>}
              {conn.state === "none" && <p className="note">No API address is configured for this build. Deploy the image (see 09 Operations), then paste its address here, or run it locally:
                <span className="d-block mono mt-1" style={{ fontSize: 12 }}>uvicorn serve.app:app --port 7860</span>
                and use <span className="mono">http://localhost:7860</span>.</p>}
            </Panel>
          </Reveal>
        </div>
        <div className="col-lg-8">
          <Reveal delay={0.06}>
            <Panel title="Clip">
              <div className="d-flex flex-wrap gap-3 align-items-center">
                <button type="button" className="btn-ctl primary" disabled={conn.state !== "up" || busy || !sample} onClick={() => run(true)}>
                  score the sample clip
                </button>
                {sample && <span className="muted" style={{ fontSize: 13 }}>Ped2 test video {sample.video}, {sample.frames} frames, lossless,
                  {" "}{(sample.bytes / 1e6).toFixed(1)} MB. The ground truth marks it abnormal from frame 30 on.</span>}
              </div>
              <hr style={{ borderColor: "var(--line)" }} />
              <div className="d-flex flex-wrap gap-2 align-items-center">
                <input className="field" type="file" accept="video/*,.avi,.mkv" onChange={(e) => setFile(e.target.files?.[0] ?? null)} aria-label="Video file" />
                <Seg label="Model" value={model} onChange={setModel}
                  options={[{ value: "mnad-ped2-pred-mem", label: "Ped2 model" }, { value: "mnad-avenue-pred-mem", label: "Avenue model" }]} />
                <button type="button" className="btn-ctl" disabled={conn.state !== "up" || busy || !file} onClick={() => run(false)}>score my clip</button>
              </div>
              <p className="note">Each model knows one camera. Footage from any other scene is out of distribution and its scores
                mean little; uploads are cut to 150 frames and scored at one to two frames per second on the server's CPU.</p>
            </Panel>
          </Reveal>
        </div>

        <AnimatePresence>
          {(job || error) && (
            <motion.div className="col-12" initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }}>
              <Panel title={job ? <>Job <span className="mono" style={{ fontSize: 12 }}>{job.job.slice(0, 8)}</span></> : "Error"}
                aside={job && <span className="label">{job.status === "queued" && job.queued_ahead ? `${job.queued_ahead} ahead · ` : ""}{job.stage}</span>}>
                {error && <p className="m-0" style={{ color: C.red }}>{error}</p>}
                {job && job.status !== "done" && job.status !== "error" && (
                  <>
                    <div className="meter"><div style={{ width: `${progress}%` }} /></div>
                    <p className="note mono">{job.stage} {job.total ? `${job.done} / ${job.total} frames` : ""}</p>
                  </>
                )}
                {job?.status === "error" && <p className="m-0" style={{ color: C.red }}>{job.error}</p>}
                {job?.status === "done" && job.result && <Result r={job.result} base={base} />}
              </Panel>
            </motion.div>
          )}
        </AnimatePresence>
      </div>
    </Screen>
  );
}

function Result({ r, base }: { r: JobResult; base: string }) {
  const data = r.scores.map((s, i) => ({ frame: i + r.frame_offset, score: Number(s.toFixed(4)) }));
  return (
    <div className="row g-3">
      <div className="col-lg-8">
        <div className="label mb-1">causal score · {r.model.name} v{r.model.version} · {r.frames} frames{r.truncated ? " (cut)" : ""} ·
          {" "}{r.fps_processing?.toFixed(2)} frames/s on the server</div>
        <div style={{ height: 220 }}>
          <ResponsiveContainer>
            <LineChart data={data} margin={{ top: 8, right: 8, left: -14, bottom: 0 }}>
              <CartesianGrid vertical={false} stroke={C.grid} />
              {r.alerts.map((a) => <ReferenceArea key={a.alert_id} x1={a.start_frame} x2={a.end_frame} fill={C.red} fillOpacity={0.12} />)}
              <XAxis dataKey="frame" type="number" domain={["dataMin", "dataMax"]} {...axisProps} />
              <YAxis domain={[0, 1]} {...axisProps} width={40} />
              <ReferenceLine y={r.threshold} stroke={C.amber} strokeDasharray="5 4" />
              <Tooltip content={<Tip title={(l) => `frame ${l}`} />} />
              <Line dataKey="score" name="score" stroke={C.memory} strokeWidth={2} dot={false} animationDuration={900} />
            </LineChart>
          </ResponsiveContainer>
        </div>
        {r.video_h264 && <video className="w-100 mt-2" style={{ borderRadius: 4, border: "1px solid var(--line)" }}
          src={absolute(r.video_url, base)} controls muted playsInline />}
      </div>
      <div className="col-lg-4">
        <div className="label mb-1">{r.alerts.length} alert{r.alerts.length === 1 ? "" : "s"} · threshold {r.threshold.toFixed(3)} · {r.persistence_frames} frames</div>
        {r.alerts.length === 0 && <p className="muted">No alert: the score never stayed above the threshold long enough.</p>}
        {r.alerts.map((a) => (
          <div className="alert-row" key={a.alert_id}>
            <img src={absolute(a.crop_url, base)} alt={`Crop of alert ${a.alert_id}`} />
            <div className="mono" style={{ fontSize: 12.5 }}>
              <div style={{ color: C.red }}>ALERT {a.alert_id}</div>
              <div>frames {a.start_frame}–{a.end_frame}</div>
              <div>raised at {a.raised_at_frame}, peak {a.score.toFixed(3)}</div>
              <div className="faint">box {a.box.join(", ")}{a.confident ? "" : " · low confidence"}</div>
            </div>
          </div>
        ))}
        <div className="d-flex gap-3 mt-2">
          <a href={absolute(r.curve_url, base)} target="_blank" rel="noreferrer">score curve</a>
          <a href={absolute(r.video_url, base)} target="_blank" rel="noreferrer">annotated video</a>
          <a href={absolute(r.alerts_url, base)} target="_blank" rel="noreferrer">alerts.jsonl</a>
        </div>
      </div>
    </div>
  );
}
