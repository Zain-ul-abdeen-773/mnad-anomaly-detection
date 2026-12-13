// Loads the site's data once. web.json is small and needed everywhere; the per-frame streams
// and the demo samples are fetched only by the pages that use them.
import { createContext, useContext, useEffect, useState, type ReactNode } from "react";
import type { DatasetKey, Sample, Stream, WebData } from "./types";

const DataContext = createContext<WebData | null>(null);

export function DataProvider({ children, fallback, failed }:
  { children: ReactNode; fallback: ReactNode; failed: (message: string) => ReactNode }) {
  const [web, setWeb] = useState<WebData | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    fetch("data/web.json").then((r) => {
      if (!r.ok) throw new Error(`data/web.json: ${r.status}`);
      return r.json();
    }).then(setWeb).catch((e: Error) => setError(e.message));
  }, []);
  if (error) return <>{failed(error)}</>;
  if (!web) return <>{fallback}</>;
  return <DataContext.Provider value={web}>{children}</DataContext.Provider>;
}

export function useWeb(): WebData {
  const web = useContext(DataContext);
  if (!web) throw new Error("DataProvider missing");
  return web;
}

const cache = new Map<string, Promise<unknown>>();
function load<T>(url: string): Promise<T> {
  if (!cache.has(url)) {
    cache.set(url, fetch(url).then((r) => {
      if (!r.ok) throw new Error(`${url}: ${r.status}`);
      return r.json();
    }).catch((e) => { cache.delete(url); throw e; }));
  }
  return cache.get(url) as Promise<T>;
}

function useLoaded<T>(url: string): { value: T | null; error: string | null } {
  const [state, setState] = useState<{ url: string; value: T | null; error: string | null }>({ url, value: null, error: null });
  useEffect(() => {
    let live = true;
    load<T>(url).then((value) => live && setState({ url, value, error: null }))
      .catch((e: Error) => live && setState({ url, value: null, error: e.message }));
    return () => { live = false; };
  }, [url]);
  return state.url === url ? state : { value: null, error: null };
}

export const useStream = (dataset: DatasetKey) => useLoaded<Stream>(`data/stream_${dataset}.json`);
export const useSample = (dataset: DatasetKey) => useLoaded<Sample>(`samples/${dataset}/sample.json`);
