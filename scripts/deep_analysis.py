"""Statistical and operational analyses from saved scores (no network is run).

1. Dense operating curve and the persistence claim (brief 11.4): the causal,
   calibrated, EMA-smoothed score is thresholded on a fine grid, with no
   persistence (k = 1 frame) and with 0.3 / 0.5 / 1.0 s. For each persistence the
   Pareto frontier gives the fewest false alarms that reach a given event
   recall. "Persistence reaches the same recall with fewer false alarms" is then
   tested directly at fixed recall levels, instead of being assumed.
2. Bootstrap confidence intervals: videos are resampled with replacement (the
   test sets have 12 and 21 videos, and frames inside a video are not
   independent), 2,000 times. Every run gets a 95 % interval on its frame AUC,
   and every memory/no-memory pair a paired interval on the gain.
3. Detection latency: for each abnormal event detected at the deployed operating
   point, the time from the first abnormal frame to the frame that raised the alert.
4. Score separation: the causal score of normal and abnormal test frames, with the
   calibrated thresholds, to show where they overlap.

Writes CSV files under ``results/analysis/``.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import rankdata

from scripts.run_offline_analyses import ONLINE_RUNS, PREDICTION_OFFSET, _per_video_labels, _videos
from src.ext.adaptive_threshold import alert_metrics
from src.ext.online_score import ScoreCalibration
from src.ext.persistence import persistence_alerts, smooth_ema

RESULTS = Path("results")
OUT = RESULTS / "analysis"
EMA_ALPHA = 0.3
PERSISTENCE = (0.0, 0.3, 0.5, 1.0)          # 0.0 = no persistence (k = 1 frame)
GRID = np.round(np.linspace(0.20, 1.0, 161), 4)
RECALL_LEVELS = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
BOOTSTRAP = 2000


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def causal_streams(dataset: str) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], float, dict]:
    run, calibration_name, fps = ONLINE_RUNS[dataset]
    archive = np.load(RESULTS / run / "scores.npz")
    payload = json.loads((RESULTS / calibration_name).read_text(encoding="utf-8"))
    calibration = ScoreCalibration(payload["psnr_low"], payload["psnr_high"], payload["distance_low"],
                                   payload["distance_high"], payload["score_lambda"])
    labels = _per_video_labels(dataset, archive, PREDICTION_OFFSET)
    smooth = {v: smooth_ema(np.array([calibration.score(p, d) for p, d in
                                      zip(archive[f"{v}__psnr"], archive[f"{v}__dist"])]), EMA_ALPHA)
              for v in _videos(archive)}
    return smooth, labels, fps, payload


def frames_for(seconds: float, fps: float) -> int:
    return max(1, round(seconds * fps))


def evaluate(smooth, labels, fps, threshold: float, k: int) -> dict[str, Any]:
    totals = {"alerts": 0, "false_alarms": 0, "events": 0, "events_detected": 0, "normal_hours": 0.0}
    for video, scores in smooth.items():
        alerts = [(a + PREDICTION_OFFSET, b + PREDICTION_OFFSET, c + PREDICTION_OFFSET)
                  for a, b, c in persistence_alerts(scores, threshold, k)]
        metrics = alert_metrics(alerts, labels[video], fps)
        totals["alerts"] += len(alerts)
        for key in ("false_alarms", "events", "events_detected", "normal_hours"):
            totals[key] += metrics[key]
    totals["event_recall"] = totals["events_detected"] / totals["events"]
    totals["false_alarms_per_hour"] = totals["false_alarms"] / totals["normal_hours"]
    return totals


def operating_dense() -> None:
    rows, claim = [], []
    for dataset in ONLINE_RUNS:
        smooth, labels, fps, _ = causal_streams(dataset)
        frontier: dict[float, list[tuple[float, int]]] = {}
        for seconds in PERSISTENCE:
            k = 1 if seconds == 0 else frames_for(seconds, fps)
            points = []
            for threshold in GRID:
                result = evaluate(smooth, labels, fps, float(threshold), k)
                rows.append({"dataset": dataset, "persistence_seconds": seconds, "persistence_frames": k,
                             "threshold": float(threshold), **result})
                points.append((result["event_recall"], result["false_alarms"]))
            frontier[seconds] = points
        for level in RECALL_LEVELS:
            best = {s: min((fa for recall, fa in pts if recall >= level - 1e-12), default=None)
                    for s, pts in frontier.items()}
            claim.append({"dataset": dataset, "recall_at_least": level,
                          **{f"min_false_alarms_{s:g}s": ("" if v is None else v) for s, v in best.items()}})
    write_csv(OUT / "operating_dense.csv", rows)
    write_csv(OUT / "persistence_claim.csv", claim)


def fast_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    positives = labels.sum()
    negatives = labels.size - positives
    if positives == 0 or negatives == 0:
        return float("nan")
    ranks = rankdata(scores)
    return float((ranks[labels == 1].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def run_arrays(run: str) -> tuple[list[np.ndarray], list[np.ndarray]]:
    archive = np.load(RESULTS / run / "scores.npz")
    names = _videos(archive)
    scores = [archive[f"{v}__score"] for v in names]
    labels_all = archive["labels"]
    labels, start = [], 0
    for s in scores:
        labels.append(labels_all[start:start + len(s)].astype(np.int64))
        start += len(s)
    return scores, labels


def bootstrap() -> None:
    summary = list(csv.DictReader((RESULTS / "summary.csv").open(encoding="utf-8")))
    rng = np.random.default_rng(2020)
    draws: dict[str, np.ndarray] = {}
    indices_by_dataset: dict[str, np.ndarray] = {}
    rows = []
    for row in summary:
        run = row["run_name"]
        scores, labels = run_arrays(run)
        n = len(scores)
        key = f"{row['dataset']}_{n}"
        if key not in indices_by_dataset:          # the same resamples for every run of a dataset
            indices_by_dataset[key] = rng.integers(0, n, size=(BOOTSTRAP, n))
        values = np.array([fast_auc(np.concatenate([labels[i] for i in sample]),
                                    np.concatenate([scores[i] for i in sample]))
                           for sample in indices_by_dataset[key]])
        draws[run] = values
        low, high = np.nanpercentile(values, [2.5, 97.5])
        rows.append({"run_name": run, "dataset": row["dataset"], "auc": float(row["auc"]),
                     "ci_low": float(low), "ci_high": float(high), "bootstrap_sd": float(np.nanstd(values)),
                     "resamples": BOOTSTRAP, "videos": n})
    write_csv(OUT / "bootstrap_auc.csv", rows)
    gains = []
    for run in draws:
        if "_mem_" not in run:
            continue
        partner = run.replace("_mem_", "_nomem_")
        if partner not in draws or len(draws[partner]) != len(draws[run]):
            continue
        difference = draws[run] - draws[partner]
        low, high = np.nanpercentile(difference, [2.5, 97.5])
        observed = next(float(r["auc"]) for r in summary if r["run_name"] == run) - \
            next(float(r["auc"]) for r in summary if r["run_name"] == partner)
        gains.append({"memory_run": run, "no_memory_run": partner, "gain": observed,
                      "ci_low": float(low), "ci_high": float(high),
                      "share_of_resamples_memory_better": float(np.nanmean(difference > 0))})
    write_csv(OUT / "bootstrap_gain.csv", gains)


def latency_and_separation() -> None:
    latency_rows, separation_rows = [], []
    for dataset in ONLINE_RUNS:
        smooth, labels, fps, payload = causal_streams(dataset)
        threshold = float(payload["score_percentiles"]["99.5"])
        k = frames_for(0.5, fps)
        for video, scores in smooth.items():
            y = labels[video]
            alerts = [(a + PREDICTION_OFFSET, b + PREDICTION_OFFSET, c + PREDICTION_OFFSET)
                      for a, b, c in persistence_alerts(scores, threshold, k)]
            start = None
            for index in range(len(y) + 1):
                abnormal = index < len(y) and y[index] == 1
                if abnormal and start is None:
                    start = index
                if not abnormal and start is not None:
                    end = index - 1
                    hits = [b for a, b, c in alerts if a <= end and start <= c]
                    latency_rows.append({"dataset": dataset, "video": video, "event_start": start, "event_end": end,
                                         "event_seconds": (end - start + 1) / fps, "detected": bool(hits),
                                         "latency_seconds": (min(hits) - start) / fps if hits else "",
                                         "persistence_seconds": k / fps})
                    start = None
            for index, value in enumerate(scores):
                separation_rows.append({"dataset": dataset, "video": video, "frame": index + PREDICTION_OFFSET,
                                        "label": int(y[index + PREDICTION_OFFSET]), "causal_score": float(value)})
    write_csv(OUT / "event_latency.csv", latency_rows)
    write_csv(OUT / "causal_scores.csv", separation_rows)


def label_sensitivity() -> None:
    """Avenue AUC under the official frame labels and under labels derived from the CUHK pixel masks."""
    official = np.load("data/frame_labels_avenue.npy").reshape(-1).astype(np.int64)
    from_masks = np.load("data/frame_labels_avenue_cuhk_mask.npy").reshape(-1).astype(np.int64)
    rows = []
    for run in sorted(p.name for p in RESULTS.glob("avenue_*") if (p / "scores.npz").exists()):
        scores, labels = run_arrays(run)
        offset = (official.size - sum(map(len, scores))) // len(scores)
        keep, start = [], 0
        for s in scores:
            keep.append(np.arange(start + offset, start + offset + len(s)))
            start += len(s) + offset
        index = np.concatenate(keep)
        if not np.array_equal(official[index], np.concatenate(labels)):
            raise RuntimeError(f"{run}: official labels do not line up with the logged labels")
        flat = np.concatenate(scores)
        rows.append({"run": run, "prediction_offset": offset, "frames": flat.size,
                     "frames_relabelled": int((official[index] != from_masks[index]).sum()),
                     "auc_official": round(100 * fast_auc(official[index], flat), 2),
                     "auc_mask_labels": round(100 * fast_auc(from_masks[index], flat), 2)})
        rows[-1]["difference"] = round(rows[-1]["auc_mask_labels"] - rows[-1]["auc_official"], 2)
    write_csv(OUT / "label_sensitivity_avenue.csv", rows)
    for row in rows:
        print("  ", row)


def main() -> None:
    label_sensitivity()
    operating_dense()
    bootstrap()
    latency_and_separation()
    for name in ("persistence_claim", "bootstrap_gain"):
        print(name)
        for row in csv.DictReader((OUT / f"{name}.csv").open(encoding="utf-8")):
            print("  ", row)


if __name__ == "__main__":
    main()
