"""Training-free analyses computed from saved evaluator outputs only.

Every input is a file an earlier step of this project wrote (``scores.npz``,
``metrics.json``, ``calibration_*.json``); every output goes to ``results/``.
No network is run here, so the script is cheap and fully reproducible.

Analyses
--------
* Online price (brief 11.1): AUC of the per-video min-max score (offline,
  needs the whole video) versus the causal score normalised with fixed
  percentiles from normal training footage, with and without the causal EMA.
* Operating curve (brief 11.4): event recall and false alarms for every
  calibrated threshold percentile x persistence time, using the same EMA,
  persistence and alert-metric code as the streaming pipeline.
* E1 sweep (brief 10.2): worst-patch PSNR x top-k distance grid, plus the
  self-test that a whole-frame patch with frac = 1.0 reproduces the paper score.
* A7 (feature distance MSE vs L2) and the fp16 parity check (brief 11.5).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

from src.eval.scores import video_anomaly_score
from src.ext.adaptive_threshold import alert_metrics
from src.ext.online_score import ScoreCalibration
from src.ext.persistence import persistence_alerts, smooth_ema

RESULTS = Path("results")
OUT = RESULTS / "analysis"
PREDICTION_OFFSET = 4
EMA_ALPHA = 0.3  # the streaming pipeline's causal smoothing constant

# Datasets for the online analyses: (run, calibration file, assumed fps).
# Ped2 ships as frames; 15 fps is the pipeline's documented assumption for
# frame folders. CUHK Avenue videos are recorded at 25 fps.
ONLINE_RUNS = {
    "ped2": ("ped2_pred_mem_e20_s2020", "calibration_ped2_e20.json", 15.0),
    "avenue": ("avenue_pred_mem_e2_s2020", "calibration_avenue_e2.json", 25.0),
}
PERSISTENCE_SECONDS = (0.3, 0.5, 1.0)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _videos(archive: np.lib.npyio.NpzFile) -> list[str]:
    return sorted({key.split("__", 1)[0] for key in archive.files if key.endswith("__psnr")})


def _per_video_labels(dataset: str, archive, offset: int) -> dict[str, np.ndarray]:
    """Full-length (unaligned) labels per video, split using the score lengths."""
    labels = np.load(Path("data") / f"frame_labels_{dataset}.npy").reshape(-1)
    result, start = {}, 0
    for name in _videos(archive):
        length = len(archive[f"{name}__psnr"]) + offset
        result[name] = labels[start : start + length]
        start += length
    if start != len(labels):
        raise ValueError(f"{dataset}: label total {len(labels)} != frames {start}")
    return result


def _auc(labels_by_video: dict[str, np.ndarray], scores: dict[str, np.ndarray], offset: int) -> float:
    y = np.concatenate([labels_by_video[name][offset:] for name in scores])
    s = np.concatenate(list(scores.values()))
    return float(roc_auc_score(y, s))


def online_price() -> None:
    rows, curve_rows = [], []
    for dataset, (run, calibration_name, fps) in ONLINE_RUNS.items():
        archive = np.load(RESULTS / run / "scores.npz")
        payload = json.loads((RESULTS / calibration_name).read_text(encoding="utf-8"))
        calibration = ScoreCalibration(
            payload["psnr_low"], payload["psnr_high"],
            payload["distance_low"], payload["distance_high"], payload["score_lambda"],
        )
        names = _videos(archive)
        labels = _per_video_labels(dataset, archive, PREDICTION_OFFSET)
        offline = {n: archive[f"{n}__score"] for n in names}
        online = {
            n: np.array([calibration.score(p, d) for p, d in
                         zip(archive[f"{n}__psnr"], archive[f"{n}__dist"])])
            for n in names
        }
        online_ema = {n: smooth_ema(v, EMA_ALPHA) for n, v in online.items()}
        offline_ema = {n: smooth_ema(v, EMA_ALPHA) for n, v in offline.items()}
        saturated = float(np.mean(np.concatenate([
            (v <= 0.0) | (v >= 1.0) for v in online.values()])))
        row = {
            "dataset": dataset,
            "run_name": run,
            "calibration": calibration_name,
            "auc_offline_minmax": _auc(labels, offline, PREDICTION_OFFSET),
            "auc_offline_minmax_ema": _auc(labels, offline_ema, PREDICTION_OFFSET),
            "auc_online_calibrated": _auc(labels, online, PREDICTION_OFFSET),
            "auc_online_calibrated_ema": _auc(labels, online_ema, PREDICTION_OFFSET),
            "fraction_scores_clipped": saturated,
        }
        row["online_price_points"] = 100 * (row["auc_offline_minmax"] - row["auc_online_calibrated_ema"])
        rows.append(row)

        # Operating curve: thresholds come ONLY from normal training footage.
        for percentile, threshold in sorted(payload["score_percentiles"].items(),
                                            key=lambda kv: float(kv[0])):
            for seconds in PERSISTENCE_SECONDS:
                k = max(1, round(seconds * fps))
                totals = {"false_alarms": 0, "normal_hours": 0.0, "events": 0,
                          "events_detected": 0, "alerts": 0}
                for name in names:
                    alerts = persistence_alerts(online_ema[name], float(threshold), k)
                    shifted = [(a + PREDICTION_OFFSET, b + PREDICTION_OFFSET,
                                c + PREDICTION_OFFSET) for a, b, c in alerts]
                    metrics = alert_metrics(shifted, labels[name], fps)
                    totals["alerts"] += len(alerts)
                    for key in ("false_alarms", "normal_hours", "events", "events_detected"):
                        totals[key] += metrics[key]
                hours = totals["normal_hours"]
                curve_rows.append({
                    "dataset": dataset,
                    "threshold_percentile": float(percentile),
                    "threshold": float(threshold),
                    "persistence_seconds": seconds,
                    "persistence_frames": k,
                    "fps_assumption": fps,
                    "alerts": totals["alerts"],
                    "false_alarms": totals["false_alarms"],
                    "normal_hours": hours,
                    "false_alarms_per_hour": totals["false_alarms"] / hours if hours else 0.0,
                    "events": totals["events"],
                    "events_detected": totals["events_detected"],
                    "event_recall": totals["events_detected"] / totals["events"],
                    "mean_alert_latency_s": k / fps,
                })
    _write_csv(OUT / "online_price.csv", rows)
    _write_csv(OUT / "operating_curve.csv", curve_rows)
    print(json.dumps(rows, indent=2))


def e1_sweep() -> None:
    rows: list[dict[str, Any]] = []
    self_tests: list[dict[str, Any]] = []
    for run in ("ped2_pred_mem_e20_s2020", "ped2_pred_mem_e2_s2020"):
        path = RESULTS / "ablations" / "E1_sweep" / run / "scores.npz"
        if not path.is_file():
            print(f"skip E1 sweep for {run}: {path} not found (evaluation not run)")
            continue
        archive = np.load(path)
        names = _videos(archive)
        labels = _per_video_labels("ped2", archive, PREDICTION_OFFSET)
        reference = json.loads((RESULTS / run / "metrics.json").read_text())["auc"]
        patches = sorted({int(k.split("__local_psnr_p")[1]) for k in archive.files if "__local_psnr_p" in k})
        fractions = sorted({float(k.split("__topk_dist_f")[1]) for k in archive.files if "__topk_dist_f" in k},
                           reverse=True)
        for patch in patches:
            for fraction in fractions:
                scores = {
                    n: video_anomaly_score(archive[f"{n}__local_psnr_p{patch}"],
                                           archive[f"{n}__topk_dist_f{fraction:g}"], 0.6)
                    for n in names
                }
                rows.append({
                    "run_name": run,
                    "patch": patch,
                    "stride": max(1, patch // 2),
                    "topk_fraction": fraction,
                    "auc": _auc(labels, scores, PREDICTION_OFFSET),
                    "is_prefixed_default": patch == 32 and fraction == 0.1,
                    "is_paper_self_test": patch == 256 and fraction == 1.0,
                    "paper_global_auc": reference,
                    "selection_note": "swept on the test set (exploratory)",
                })
        # Self-test (brief 10.2): a whole-frame patch and frac = 1.0 must give
        # the paper's signals. They agree to float32 precision; the only
        # difference is summation order / float32 log, which can swap a
        # handful of near-tied frame pairs, so AUC is checked to 1e-4.
        psnr_gap = max(float(np.abs(archive[f"{n}__local_psnr_p256"] - archive[f"{n}__psnr"]).max())
                       for n in names)
        dist_gap = max(float((np.abs(archive[f"{n}__topk_dist_f1"] - archive[f"{n}__dist"])
                              / np.abs(archive[f"{n}__dist"]).clip(1e-30)).max()) for n in names)
        test = next(r for r in rows if r["run_name"] == run and r["is_paper_self_test"])
        auc_gap = abs(test["auc"] - reference)
        self_tests.append({"run_name": run, "max_abs_psnr_difference_db": psnr_gap,
                           "max_rel_distance_difference": dist_gap,
                           "self_test_auc": test["auc"], "paper_score_auc": reference,
                           "abs_auc_difference": auc_gap,
                           "passed": psnr_gap < 1e-3 and dist_gap < 1e-4 and auc_gap < 1e-4})
        print(f"E1 self-test {run}: max |dPSNR| = {psnr_gap:.2e} dB, max rel |dD| = {dist_gap:.2e}, "
              f"|dAUC| = {auc_gap:.2e} -> {'PASS' if self_tests[-1]['passed'] else 'FAIL'}")
        if not self_tests[-1]["passed"]:
            raise AssertionError("E1 self-test failed: full-frame settings must equal the paper score")
    if rows:
        _write_csv(RESULTS / "ablations" / "E1_sweep.csv", rows)
        _write_csv(RESULTS / "ablations" / "E1_self_test.csv", self_tests)


def a7_and_fp16() -> None:
    a7 = []
    for run in ("ped2_pred_mem_e2_s2020", "ped2_pred_mem_e20_s2020"):
        l2_path = RESULTS / "ablations" / "A7_runs" / f"{run}_l2" / "metrics.json"
        if not l2_path.is_file():
            print(f"skip A7 for {run}: not run")
            continue
        base = json.loads((RESULTS / run / "metrics.json").read_text())
        l2 = json.loads(l2_path.read_text())
        for name, metrics in (("mse (official)", base), ("l2 (paper text)", l2)):
            a7.append({"run_name": run, "distance": name, "auc": metrics["auc"],
                       "auc_dist_only": metrics["auc_dist_only"],
                       "macro_auc": metrics["macro_auc"],
                       "epochs": metrics.get("configured_epochs") or json.loads(
                           (RESULTS / run / "run_info.json").read_text())["config"]["epochs"]})
    if a7:
        _write_csv(RESULTS / "ablations" / "A7.csv", a7)
    fp16 = []
    for run in ("ped2_pred_mem_e20_s2020", "ped2_pred_nomem_e20_s2020"):
        path = RESULTS / "ablations" / "E9_fp16" / run
        if not (path / "metrics.json").is_file():
            print(f"skip fp16 parity for {run}: not run")
            continue
        base = json.loads((RESULTS / run / "metrics.json").read_text())
        half = json.loads((path / "metrics.json").read_text())
        s32 = np.load(RESULTS / run / "scores.npz")["scores"]
        s16 = np.load(path / "scores.npz")["scores"]
        fp16.append({"run_name": run, "auc_fp32": base["auc"], "auc_fp16": half["auc"],
                     "auc_change_points": 100 * (half["auc"] - base["auc"]),
                     "max_abs_score_difference": float(np.abs(s32 - s16).max()),
                     "fps_fp32_evaluator": base["fps"], "fps_fp16_evaluator": half["fps"]})
    if fp16:
        _write_csv(RESULTS / "ablations" / "E9_fp16.csv", fp16)


def minmax_artefact() -> None:
    """Per-video min-max forces each video's lowest frame to 0. In a video that is
    abnormal from start to end this guarantees low-scored abnormal frames.
    Quantify it: AUC with and without the single-class videos, and the share of
    their frames scoring below the median normal frame."""
    rows = []
    for run in ("ped2_pred_mem_e2_s2020", "ped2_pred_nomem_e2_s2020",
                "ped2_pred_mem_e20_s2020", "ped2_pred_nomem_e20_s2020"):
        archive = np.load(RESULTS / run / "scores.npz")
        names = _videos(archive)
        labels = {n: v[PREDICTION_OFFSET:] for n, v in
                  _per_video_labels("ped2", archive, PREDICTION_OFFSET).items()}
        scores = {n: archive[f"{n}__score"] for n in names}
        single = [n for n in names if np.unique(labels[n]).size == 1]
        two = [n for n in names if n not in single]
        normal = np.concatenate([scores[n][labels[n] == 0] for n in names])
        single_scores = np.concatenate([scores[n] for n in single])
        y_all = np.concatenate([labels[n] for n in names])
        y_two = np.concatenate([labels[n] for n in two])
        rows.append({
            "run_name": run,
            "single_class_videos": " ".join(single),
            "auc_all_videos": float(roc_auc_score(y_all, np.concatenate([scores[n] for n in names]))),
            "auc_two_class_videos_only": float(roc_auc_score(y_two, np.concatenate([scores[n] for n in two]))),
            "share_single_class_frames_below_median_normal": float(np.mean(single_scores < np.median(normal))),
            "single_class_frames": int(len(single_scores)),
        })
    _write_csv(OUT / "minmax_artefact.csv", rows)
    print(json.dumps(rows, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=("online", "e1", "a7", "minmax"), default=None)
    args = parser.parse_args()
    if args.only in (None, "online"):
        online_price()
    if args.only in (None, "e1"):
        e1_sweep()
    if args.only in (None, "a7"):
        a7_and_fp16()
    if args.only in (None, "minmax"):
        minmax_artefact()


if __name__ == "__main__":
    main()
