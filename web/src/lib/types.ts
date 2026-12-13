// Shapes of web/public/data/*.json, written by scripts/build_web_data.py.

export type DatasetKey = "ped2" | "avenue";

export interface VideoCount { video: string; frames: number; abnormal?: number; events?: number }

export interface DatasetInfo {
  label: string; fps: number; resolution: string; train: VideoCount[]; test: VideoCount[];
  version: string; content_sha256: string; files: number;
}

export interface HeadlineRow {
  run: string; dataset: DatasetKey; variant: "pred" | "recon"; epochs: number; memory: boolean;
  auc: number; psnr_only: number | null; dist_only: number | null; macro: number; paper: number;
}

export interface Interval { run: string; dataset?: string; auc?: number; gain?: number; low: number; high: number; share?: number }

export interface SettingRow { setting: string; value: string; auc: number; psnr_only: number | null; dist_only: number | null; run: string }

export interface UsageRow { setting: string; items: number; used: number; busiest: number; cosine: number }

export interface RobustRow { condition: string; level: string; run: string; auc: number; psnr_only: number | null }

export interface OperatingRow {
  dataset: DatasetKey; percentile: number; threshold: number; persistence: number; alerts: number; false_alarms: number;
  recall: number; events: number; detected: number;
}

export interface ModelRow {
  name: string; version: string; stage: "production" | "candidate" | "archived"; dataset: DatasetKey;
  auc: number; epochs: number; sha256: string; release: string | null; data_sha256: string;
}

export interface WebData {
  generated: string; commit: string; numbers: Record<string, string>;
  datasets: Record<DatasetKey, DatasetInfo>;
  headline: HeadlineRow[];
  seeds: { seed: number; memory: boolean; auc: number }[];
  bootstrap: { auc: Interval[]; gain: Interval[] };
  training: { loss: Record<string, { epoch: number; loss: number; reconstruction: number }[]>;
              auc_vs_epoch: Record<string, { epoch: number; auc: number }[]> };
  retraining: { A2: SettingRow[]; A3: SettingRow[]; A6: SettingRow[]; usage: UsageRow[];
                recon_lr: { setting: string; value: string; auc: number; run: string }[] };
  robustness: RobustRow[];
  streaming: { operating: OperatingRow[];
               latency: { dataset: DatasetKey; video: string; seconds: number; detected: boolean; latency: number | null }[];
               speed: { setting: string; ms: number; fps: number; device: string }[] };
  registry: { models: ModelRow[]; data: { name: string; version: string; content_sha256: string; status: string }[];
              stages: number; runs: number; workflows: string[] };
  not_run: [string, string][];
  media: string[];
  samples: { file: string; dataset: DatasetKey; video: string; first_frame: number; frames: number; fps: number;
             bytes: number; model: string }[];
}

export interface StreamVideo { psnr: number[]; dist: number[]; offline: number[]; labels: number[] }

export interface Stream {
  dataset: DatasetKey; label: string; run: string; fps: number; offset: number; ema_alpha: number;
  persistence_seconds: number[];
  calibration: { source_videos: string[]; psnr_low: number; psnr_high: number; distance_low: number;
                 distance_high: number; lambda: number; percentiles: Record<string, number>; default_percentile: string };
  videos: Record<string, StreamVideo>;
}

/** A short test window for the in-browser engine (web/public/samples/<dataset>/sample.json). */
export interface Sample {
  dataset: DatasetKey; video: string; first_frame: number; frames: number; fps: number; model: string; onnx: string;
  why: string; size: number; per_row: number; per_sprite: number; window: number; ema: number;
  sprites: { file: string; frames: number }[];
  labels: number[];
  calibration: { psnr_low: number; psnr_high: number; distance_low: number; distance_high: number; lambda: number;
                 percentiles: Record<string, number>; threshold: number };
  reference: { frame: number; psnr: number; dist: number; raw: number; score: number }[];
}
