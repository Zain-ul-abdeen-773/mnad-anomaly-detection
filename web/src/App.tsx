import { AnimatePresence, motion, useReducedMotion } from "framer-motion";
import { lazy, Suspense, useEffect, useState } from "react";
import { HashRouter, Link, Navigate, NavLink, Route, Routes, useLocation } from "react-router-dom";
import { Icon } from "./components/ui";
import { DataProvider, useWeb } from "./lib/data";
import { REPO } from "./lib/links";
import { ThemeProvider, useTheme } from "./lib/theme";

const Home = lazy(() => import("./pages/Home"));
const Demo = lazy(() => import("./pages/Demo"));
const Analysis = lazy(() => import("./pages/Analysis"));
const Method = lazy(() => import("./pages/Method"));
const System = lazy(() => import("./pages/System"));

const LINKS = [
  { to: "/demo", label: "Demo" },
  { to: "/analysis", label: "Analysis" },
  { to: "/method", label: "Method" },
  { to: "/system", label: "System" },
];

function Nav() {
  const { theme, toggle } = useTheme();
  const [open, setOpen] = useState(false);
  const location = useLocation();
  useEffect(() => setOpen(false), [location.pathname]);
  return (
    <>
      <nav className="site-nav" aria-label="Main">
        <div className="container inner">
          <Link to="/" className="brand">
            <svg width="24" height="24" viewBox="0 0 24 24" aria-hidden="true">
              <rect x="1" y="1" width="22" height="22" rx="6" fill="currentColor" opacity="0.08" />
              <path d="M5 15.5h3l2-6 3 9 2-5h4" fill="none" stroke="var(--accent)" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
            MNAD-SA <small className="d-none d-xl-inline">video anomaly detection</small>
          </Link>
          <ul className="nav-links">
            {LINKS.map((l) => <li key={l.to}><NavLink to={l.to}>{l.label}</NavLink></li>)}
          </ul>
          <div className="nav-tools">
            <a className="btn btn-sm btn-outline-secondary hide-sm" href="downloads/MNAD-SA_report.pdf">Report (PDF)</a>
            <a className="btn btn-outline-secondary btn-icon hide-sm" href={REPO} target="_blank" rel="noreferrer" aria-label="Source code on GitHub">
              <Icon name="github" /></a>
            <button type="button" className="btn btn-outline-secondary btn-icon" onClick={toggle}
              aria-label={theme === "dark" ? "Switch to light theme" : "Switch to dark theme"}>
              <Icon name={theme === "dark" ? "sun" : "moon"} /></button>
            <button type="button" className="btn btn-outline-secondary btn-icon menu-toggle" onClick={() => setOpen((o) => !o)}
              aria-expanded={open} aria-controls="mobile-menu" aria-label="Menu"><Icon name={open ? "close" : "menu"} /></button>
          </div>
        </div>
      </nav>
      <AnimatePresence>
        {open && (
          <motion.div id="mobile-menu" className="mobile-menu" initial={{ opacity: 0, y: -6 }} animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -6 }} transition={{ duration: 0.15 }}>
            <NavLink to="/" end>Home</NavLink>
            {LINKS.map((l) => <NavLink key={l.to} to={l.to}>{l.label}</NavLink>)}
            <a href="downloads/MNAD-SA_report.pdf">Report (PDF)</a>
            <a href={REPO} target="_blank" rel="noreferrer">Source code</a>
          </motion.div>
        )}
      </AnimatePresence>
    </>
  );
}

function Footer() {
  const web = useWeb();
  const build = (import.meta.env.VITE_COMMIT || web.commit).slice(0, 7);
  return (
    <footer className="site-footer">
      <div className="container d-flex flex-wrap gap-3 justify-content-between">
        <div>MNAD-SA · AI-441 Computer Vision project · a re-implementation of Park et al., CVPR 2020</div>
        <div className="d-flex flex-wrap gap-3">
          <a href="downloads/MNAD-SA_report.pdf">Report</a>
          <a href="downloads/viva_prep_guidebook.pdf">Viva guide</a>
          <a href={REPO} target="_blank" rel="noreferrer">Code</a>
          <a href="legacy/">Previous site</a>
          <span className="mono">build {build}</span>
        </div>
      </div>
    </footer>
  );
}

function Pages() {
  const location = useLocation();
  const reduce = useReducedMotion();
  const top = location.pathname.split("/")[1] ?? "";
  useEffect(() => { window.scrollTo(0, 0); }, [top]);
  return (
    <AnimatePresence mode="wait" initial={false}>
      <motion.main key={top} initial={reduce ? false : { opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}
        transition={{ duration: 0.15 }}>
        <Suspense fallback={<div className="loading">Loading…</div>}>
          <Routes location={location}>
            <Route path="/" element={<Home />} />
            <Route path="/demo/*" element={<Demo />} />
            <Route path="/analysis" element={<Navigate to="/analysis/summary" replace />} />
            <Route path="/analysis/:section" element={<Analysis />} />
            <Route path="/method" element={<Method />} />
            <Route path="/system" element={<System />} />
            <Route path="*" element={<div className="container page-head"><h1>Page not found</h1>
              <p className="lead">There is nothing at this address. <Link to="/">Go to the start page</Link>.</p></div>} />
          </Routes>
        </Suspense>
      </motion.main>
    </AnimatePresence>
  );
}

export default function App() {
  return (
    <ThemeProvider>
      <HashRouter future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
        <Nav />
        <DataProvider fallback={<div className="loading">Loading…</div>}
          failed={(m) => <div className="container page-head"><h1>Could not load the site data</h1><p className="lead">{m}</p></div>}>
          <Pages />
          <Footer />
        </DataProvider>
      </HashRouter>
    </ThemeProvider>
  );
}
