import { AnimatePresence, motion } from "framer-motion";
import { useCallback, useEffect, useState, type ComponentType } from "react";
import { DataContext, PresentContext, type AppData } from "./components/ui";
import { apiBase, health } from "./lib/api";
import type { Stream, WebData } from "./lib/types";
import Data from "./screens/Data";
import Memory from "./screens/Memory";
import Method from "./screens/Method";
import Operations from "./screens/Operations";
import Overview from "./screens/Overview";
import Results from "./screens/Results";
import Robustness from "./screens/Robustness";
import StreamScreen from "./screens/Stream";
import TryIt from "./screens/TryIt";

const SCREENS: { id: string; title: string; C: ComponentType }[] = [
  { id: "overview", title: "Overview", C: Overview },
  { id: "data", title: "Data", C: Data },
  { id: "method", title: "Method", C: Method },
  { id: "results", title: "Results", C: Results },
  { id: "memory", title: "The memory", C: Memory },
  { id: "robustness", title: "Robustness", C: Robustness },
  { id: "stream", title: "Live replay", C: StreamScreen },
  { id: "try", title: "Try the API", C: TryIt },
  { id: "ops", title: "Operations", C: Operations },
];

function useApiState() {
  const [state, setState] = useState<"none" | "checking" | "ok" | "down">(apiBase() ? "checking" : "none");
  useEffect(() => {
    if (!apiBase()) return;
    health(apiBase(), AbortSignal.timeout(12000)).then((h) => setState(h.status === "ok" ? "ok" : "down"))
      .catch(() => setState("down"));
  }, []);
  return state;
}

function StatusBar({ data, mode, setMode }: { data: AppData; mode: "explore" | "present"; setMode: (m: "explore" | "present") => void }) {
  const api = useApiState();
  const prod = data.web.registry.models.filter((m) => m.stage === "production");
  return (
    <header className="statusbar">
      <a href="#overview" className="wordmark text-decoration-none">MNAD-SA<span>video anomaly detection</span></a>
      <div className="indicators" aria-label="System status">
        <span className="indicator"><span className={`dot ${api === "ok" ? "ok" : api === "down" ? "bad" : api === "checking" ? "warn" : ""}`} />
          API <b>{api === "ok" ? "online" : api === "down" ? "offline" : api === "checking" ? "…" : "not set"}</b></span>
        <span className="indicator">MODELS <b>{prod.map((m) => `${m.dataset} v${m.version}`).join(" · ")}</b></span>
        <span className="indicator">DATA <b>v{data.web.datasets.ped2.version}</b></span>
        <span className="indicator">BUILD <b>{(import.meta.env.VITE_COMMIT || data.web.commit).slice(0, 7)}</b></span>
      </div>
      <span className="spacer" />
      <div className="modeswitch" role="group" aria-label="View mode">
        <button type="button" className={mode === "explore" ? "on" : ""} onClick={() => setMode("explore")}>Explore</button>
        <button type="button" className={mode === "present" ? "on" : ""} onClick={() => setMode("present")}>Present</button>
      </div>
      <a className="barlink d-none d-md-inline" href="downloads/MNAD-SA_report.pdf">report.pdf</a>
    </header>
  );
}

function Rail({ active }: { active: string }) {
  return (
    <nav className="rail" aria-label="Sections">
      {SCREENS.map((s, i) => (
        <a key={s.id} href={`#${s.id}`} className={active === s.id ? "active" : ""}>
          <span className="idx">{String(i + 1).padStart(2, "0")}</span>{s.title}
        </a>
      ))}
      <div className="foot">
        Press <span className="mono">P</span> to present. Numbers come from the project's result files and match the report.
        <br /><a href="legacy/">previous site</a>
      </div>
    </nav>
  );
}

function Explore() {
  const [active, setActive] = useState("overview");
  useEffect(() => {
    const seen = new IntersectionObserver((entries) => {
      const visible = entries.filter((e) => e.isIntersecting).sort((a, b) => a.boundingClientRect.top - b.boundingClientRect.top);
      if (visible[0]) setActive(visible[0].target.id);
    }, { rootMargin: "-45% 0px -50% 0px" });
    SCREENS.forEach((s) => { const el = document.getElementById(s.id); if (el) seen.observe(el); });
    return () => seen.disconnect();
  }, []);
  return (
    <>
      <Rail active={active} />
      <main className="explore" id="main">{SCREENS.map(({ id, C }) => <C key={id} />)}</main>
    </>
  );
}

function Present({ exit }: { exit: () => void }) {
  const [index, setIndex] = useState(0);
  const [dir, setDir] = useState(1);
  const go = useCallback((d: number) => {
    setDir(d);
    setIndex((i) => Math.max(0, Math.min(SCREENS.length - 1, i + d)));
  }, []);
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement).closest("input, select, textarea")) return;
      if (["ArrowRight", "PageDown", " "].includes(e.key)) { e.preventDefault(); go(1); }
      if (["ArrowLeft", "PageUp"].includes(e.key)) { e.preventDefault(); go(-1); }
      if (e.key === "Escape") exit();
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, [go, exit]);
  const { C, id, title } = SCREENS[index];
  return (
    <PresentContext.Provider value={true}>
      <div className="present">
        <AnimatePresence mode="popLayout" initial={false} custom={dir}>
          <motion.div key={id} className="slide" custom={dir}
            variants={{ enter: (d: number) => ({ x: d * 60, opacity: 0 }), center: { x: 0, opacity: 1 }, leave: (d: number) => ({ x: -d * 60, opacity: 0 }) }}
            initial="enter" animate="center" exit="leave" transition={{ duration: 0.38, ease: [0.2, 0.7, 0.2, 1] }}>
            <C />
            <div style={{ height: 60 }} />
          </motion.div>
        </AnimatePresence>
      </div>
      <div className="present-nav">
        <button type="button" onClick={() => go(-1)} disabled={index === 0} aria-label="Previous">←</button>
        <span>{String(index + 1).padStart(2, "0")} / {String(SCREENS.length).padStart(2, "0")} · {title}</span>
        <div className="track"><div style={{ width: `${((index + 1) / SCREENS.length) * 100}%` }} /></div>
        <span className="d-none d-md-inline">← → to move · Esc to explore</span>
        <button type="button" onClick={() => go(1)} disabled={index === SCREENS.length - 1} aria-label="Next">→</button>
      </div>
    </PresentContext.Provider>
  );
}

export default function App() {
  const [data, setData] = useState<AppData | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [mode, setMode] = useState<"explore" | "present">(() => (location.hash === "#present" ? "present" : "explore"));

  useEffect(() => {
    const get = <T,>(url: string) => fetch(url).then((r) => { if (!r.ok) throw new Error(`${url}: ${r.status}`); return r.json() as Promise<T>; });
    Promise.all([get<WebData>("data/web.json"), get<Stream>("data/stream_ped2.json"), get<Stream>("data/stream_avenue.json")])
      .then(([web, ped2, avenue]) => setData({ web, streams: { ped2, avenue } }))
      .catch((e: Error) => setError(e.message));
  }, []);
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement).closest("input, select, textarea")) return;
      if (e.key.toLowerCase() === "p" && !e.ctrlKey && !e.metaKey) setMode((m) => (m === "present" ? "explore" : "present"));
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, []);
  useEffect(() => { document.body.style.overflow = mode === "present" ? "hidden" : ""; }, [mode]);

  if (error) return <div className="p-5 mono">Could not load the result data: {error}</div>;
  if (!data) return <div className="p-5 label">loading results…</div>;
  return (
    <DataContext.Provider value={data}>
      <a className="skip" href="#main">Skip to content</a>
      <StatusBar data={data} mode={mode} setMode={setMode} />
      {mode === "explore" ? <Explore /> : <Present exit={() => setMode("explore")} />}
    </DataContext.Provider>
  );
}
