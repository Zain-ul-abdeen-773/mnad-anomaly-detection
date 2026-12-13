// Light and dark themes. The page colours live in CSS (styles.css, keyed on data-bs-theme);
// charts need concrete values, so the same palette is mirrored here. Both series palettes
// pass the categorical checks (lightness band, chroma, colour-blind separation, contrast)
// against their own surface.
import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from "react";

export type ThemeName = "light" | "dark";

const PALETTES = {
  light: {
    memory: "#1f6fd6", nomem: "#e0620d", aqua: "#0a9b7a", violet: "#6a4ce2", paper: "#8a8f96",
    alert: "#d93036", threshold: "#b7791f", truth: "#9aa1a9",
    grid: "#eceef1", axis: "#c9cdd3", tick: "#6b7280", ink: "#16191d", surface: "#ffffff", muted: "#d5d9de",
  },
  dark: {
    memory: "#3b8cf0", nomem: "#f47230", aqua: "#12b88f", violet: "#8b72ef", paper: "#8a8f96",
    alert: "#ef5a5f", threshold: "#e3a440", truth: "#7b838d",
    grid: "#232830", axis: "#363d47", tick: "#8a929c", ink: "#e6e9ee", surface: "#161a20", muted: "#3a414b",
  },
} as const;

export type Palette = { [K in keyof typeof PALETTES.light]: string };

interface ThemeValue { theme: ThemeName; c: Palette; toggle: () => void }
const ThemeContext = createContext<ThemeValue | null>(null);
const KEY = "mnad.theme";

function initial(): ThemeName {
  try {
    const saved = localStorage.getItem(KEY);
    if (saved === "light" || saved === "dark") return saved;
  } catch { /* storage blocked */ }
  return window.matchMedia?.("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

export function ThemeProvider({ children }: { children: ReactNode }) {
  const [theme, setTheme] = useState<ThemeName>(initial);
  useEffect(() => {
    document.documentElement.setAttribute("data-bs-theme", theme);
    document.querySelector('meta[name="theme-color"]')?.setAttribute("content", theme === "dark" ? "#0f1115" : "#ffffff");
  }, [theme]);
  const toggle = useCallback(() => setTheme((t) => {
    const next = t === "dark" ? "light" : "dark";
    try { localStorage.setItem(KEY, next); } catch { /* ignore */ }
    return next;
  }), []);
  const value = useMemo(() => ({ theme, c: PALETTES[theme], toggle }), [theme, toggle]);
  return <ThemeContext.Provider value={value}>{children}</ThemeContext.Provider>;
}

export function useTheme(): ThemeValue {
  const value = useContext(ThemeContext);
  if (!value) throw new Error("ThemeProvider missing");
  return value;
}

/** Axis styling shared by every Recharts chart. */
export function useAxis() {
  const { c } = useTheme();
  return useMemo(() => ({ stroke: c.axis, tick: { fill: c.tick, fontSize: 12 }, tickLine: false }) as const, [c]);
}
