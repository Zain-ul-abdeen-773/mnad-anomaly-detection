import { useCallback, useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { ScoreChart } from "../../components/ScoreChart";
import { Seg } from "../../components/ui";
import { absolute, apiBase, health, setApiBase, status, submit, type Health, type JobStatus } from "../../lib/api";
import { useWeb } from "../../lib/data";
import { IMAGE } from "../../lib/links";
import type { DatasetKey } from "../../lib/types";

type Conn = { state: "none" } | { state: "checking" } | { state: "up"; health: Health } | { state: "down"; error: string };

/** Controls for the scoring server; the result is rendered into the page's main column. */
export function ServerRun({ dataset: initial }: { dataset: DatasetKey }) {
  const web = useWeb();
  const [base, setBase] = useState(apiBase() || "http://localhost:7860");
  const [draft, setDraft] = useState(base);
  const [conn, setConn] = useState<Conn>({ state: "checking" });
  const [dataset, setDataset] = useState<DatasetKey>(initial);
  const [useSample, setUseSample] = useState(true);
  const [file, setFile] = useState<File | null>(null);
  const [job, setJob] = useState<JobStatus | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const timer = useRef<number | null>(null);
  const sample = web.samples.find((s) => s.dataset === dataset);
  const [slot, setSlot] = useState<HTMLElement | null>(null);
  useEffect(() => { setSlot(document.getElementById("server-result")); }, []);

  const check = useCallback(async (url: string) => {
    setConn({ state: "checking" });
    try { setConn({ state: "up", health: await health(url, AbortSignal.timeout(8000)) }); }
    catch (e) { setConn({ state: "down", error: (e as Error).message }); }
  }, []);
  useEffect(() => { void check(base); }, [base, check]);
  // While the server is down, keep looking quietly, so a server started after the page opened is picked up.
  useEffect(() => {
    if (conn.state !== "down") return;
    const id = window.setInterval(() => {
      health(base, AbortSignal.timeout(3000)).then((h) => setConn({ state: "up", health: h })).catch(() => undefined);
    }, 4000);
    return () => clearInterval(id);
  }, [conn.state, base]);
  // Avenue has no server test clip: offer the upload directly.
  useEffect(() => { setUseSample(Boolean(sample)); }, [sample]);
  useEffect(() => () => { if (timer.current) clearTimeout(timer.current); }, []);

  const follow = (id: string) => {
    const step = async () => {
      try {
        const s = await status(id, base);
        setJob(s);
        if (s.status === "done" || s.status === "error") { setBusy(false); return; }
      } catch (e) { setError((e as Error).message); setBusy(false); return; }
      timer.current = window.setTimeout(step, 1000);
    };
    void step();
  };

  const run = async () => {
    setError(null); setJob(null); setBusy(true);
    try {
      let blob: Blob, name: string;
      if (useSample && sample) {
        const r = await fetch(sample.file);
        if (!r.ok) throw new Error(`could not load the test clip (${r.status})`);
        blob = await r.blob(); name = sample.file.split("/").pop()!;
      } else {
        if (!file) throw new Error("Choose a video file first.");
        blob = file; name = file.name;
      }
      const id = await submit(blob, name, `mnad-${dataset}-pred-mem`, 99.5, 0.5, base);
      setJob({ job: id, status: "queued", stage: "queued", done: 0, total: null, queued_ahead: 0 });
      follow(id);
    } catch (e) { setError((e as Error).message); setBusy(false); }
  };

  const result = job?.status === "done" ? job.result : undefined;
  const progress = job?.total ? Math.min(100, (100 * job.done) / job.total) : 0;

  return (
    <>
      <div>
        <div className="small-caps mb-2">Server address</div>
        <form className="d-flex gap-2" onSubmit={(e) => { e.preventDefault(); const u = draft.trim().replace(/\/$/, ""); setApiBase(u); setBase(u); }}>
          <input className="form-control form-control-sm" value={draft} onChange={(e) => setDraft(e.target.value)}
            aria-label="Server address" spellCheck={false} inputMode="url" />
          <button className="btn btn-sm btn-outline-secondary" type="submit">Connect</button>
        </form>
        <div className="d-flex align-items-center gap-2 small mt-2">
          <span className={`dot ${conn.state === "up" ? "ok" : conn.state === "down" ? "bad" : "warn"}`} />
          {conn.state === "up" && <span>Connected · {conn.health.device} · {conn.health.models.length} models</span>}
          {conn.state === "checking" && <span>Checking…</span>}
          {conn.state === "down" && <span className="text-secondary">Not reachable</span>}
        </div>
        {conn.state === "down" && (
          <div className="small text-secondary mt-2">
            Start the server on any machine with Docker, then connect to it here:
            <pre className="cmd mt-2">docker run -p 7860:7860 {IMAGE}</pre>
            The image downloads the released models and checks their SHA-256 on start-up.
          </div>
        )}
      </div>
      <div>
        <div className="small-caps mb-2">Model</div>
        <Seg label="Model" value={dataset} onChange={setDataset}
          options={[{ value: "ped2", label: "UCSD Ped2" }, { value: "avenue", label: "CUHK Avenue" }]} />
      </div>
      <div className="d-grid gap-2">
        <div className="small-caps">Footage</div>
        <label className="option">
          <input type="radio" name="server-source" checked={useSample} disabled={!sample} onChange={() => setUseSample(true)} />
          <span><span className="t d-block">Test clip</span>
            <span className="d d-block">{sample ? `Ped2 test video ${sample.video}, ${sample.frames} frames, lossless (${(sample.bytes / 1e6).toFixed(1)} MB).`
              : "Only the Ped2 test clip is available for the server; upload a clip for Avenue."}</span></span>
        </label>
        <label className="option">
          <input type="radio" name="server-source" checked={!useSample} onChange={() => setUseSample(false)} />
          <span className="flex-grow-1"><span className="t d-block">Your own video</span>
            <span className="d d-block mb-2">The server scores up to 150 frames.</span>
            {!useSample && <input className="form-control form-control-sm" type="file" accept="video/*,.avi,.mkv" onChange={(e) => setFile(e.target.files?.[0] ?? null)} />}
          </span>
        </label>
      </div>
      <button type="button" className="btn btn-primary" disabled={conn.state !== "up" || busy || (useSample ? !sample : !file)} onClick={run}>
        {busy ? "Scoring…" : "Send to the server"}</button>

      {slot && createPortal(
        <div className="card"><div className="card-body">
          {!job && !error && <p className="text-secondary m-0">Results from the server appear here.</p>}
          {error && <p className="text-danger m-0" role="alert">{error}</p>}
          {job && job.status !== "done" && job.status !== "error" && (
            <div>
              <div className="d-flex justify-content-between small mb-1"><span>{job.stage}{job.queued_ahead ? ` · ${job.queued_ahead} ahead` : ""}</span>
                <span className="num">{job.total ? `${job.done} / ${job.total} frames` : ""}</span></div>
              <div className="progress"><div className="progress-bar" style={{ width: `${progress}%` }} /></div>
            </div>
          )}
          {job?.status === "error" && <p className="text-danger m-0">{job.error}</p>}
          {result && (
            <div className="d-grid gap-3">
              <div className="small text-secondary">{result.model.name} v{result.model.version} · {result.frames} frames
                {result.truncated ? " (cut to the limit)" : ""} · {result.fps_processing.toFixed(2)} frames/s on the server</div>
              <ScoreChart label="Server score per frame" frames={result.frame_offset + result.scores.length}
                scores={[...Array(result.frame_offset).fill(null), ...result.scores]} threshold={result.threshold}
                alerts={result.alerts.map((a) => [a.start_frame, a.raised_at_frame, a.end_frame])} fps={result.fps_source} />
              {result.video_h264 && <video className="w-100 rounded border" src={absolute(result.video_url, base)} controls muted playsInline />}
              <div>
                <div className="small-caps mb-1">{result.alerts.length} alert{result.alerts.length === 1 ? "" : "s"}</div>
                {result.alerts.map((a) => (
                  <div className="alert-item" key={a.alert_id}>
                    <img src={absolute(a.crop_url, base)} alt={`Region of alert ${a.alert_id}`} />
                    <div>Frames {a.start_frame}–{a.end_frame}, raised at frame {a.raised_at_frame}, peak score {a.score.toFixed(3)}
                      {a.confident ? "" : " · low confidence box"}</div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div></div>, slot)}
    </>
  );
}
