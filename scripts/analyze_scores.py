"""Build score-only ablation tables from completed benchmark evaluations."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from sklearn.metrics import roc_auc_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.eval.scores import minmax, video_anomaly_score
from src.ext.persistence import smooth_ema, smooth_gaussian


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"No rows to write to {path}.")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _auc_row(labels: np.ndarray, scores: np.ndarray, per_video: dict[str, np.ndarray]) -> tuple[float, float]:
    frame_auc = float(roc_auc_score(labels, scores))
    video_values = [
        float(roc_auc_score(video_labels, video_scores))
        for video_labels, video_scores in per_video.values()
        if np.unique(video_labels).size == 2
    ]
    return frame_auc, float(np.mean(video_values)) if video_values else float("nan")


def _labels_by_video(
    dataset: str, per_video: dict[str, np.ndarray], offset: int
) -> dict[str, np.ndarray]:
    labels = np.load(Path("data") / f"frame_labels_{dataset}.npy", allow_pickle=False).reshape(-1)
    result: dict[str, np.ndarray] = {}
    start = 0
    for name, scores in per_video.items():
        full_length = len(scores) + offset
        result[name] = labels[start + offset : start + full_length]
        start += full_length
    if start != len(labels):
        raise ValueError(f"Label/video alignment failed for {dataset}: {start} != {len(labels)}")
    return result


def _global_components(
    archive: np.lib.npyio.NpzFile, prefix: str, use_memory: bool, lam: float
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    psnr_raw = archive[f"{prefix}__psnr"]
    psnr_score = 1.0 - minmax(psnr_raw)
    if not use_memory:
        return psnr_score, None, psnr_score
    dist_score = minmax(archive[f"{prefix}__dist"])
    return psnr_score, dist_score, video_anomaly_score(
        psnr_raw, archive[f"{prefix}__dist"], lam
    )


def score_ablations(results_root: Path = Path("results")) -> None:
    output = results_root / "ablations"
    output.mkdir(parents=True, exist_ok=True)

    # A1: the fixed-seed, two-epoch memory comparison already run in Level A.
    rows_a1 = []
    for dataset in ("ped2", "avenue"):
        for variant in ("pred", "recon"):
            pair = []
            for suffix, memory in (("nomem", False), ("mem", True)):
                run = f"{dataset}_{variant}_{suffix}_e2_s2020"
                metrics = json.loads((results_root / run / "metrics.json").read_text())
                pair.append(metrics["auc"])
                rows_a1.append(
                    {
                        "dataset": dataset,
                        "variant": variant,
                        "setting": "memory_on" if memory else "memory_off",
                        "seed": 2020,
                        "epochs": 2,
                        "auc": metrics["auc"],
                        "auc_psnr_only": metrics.get("auc_psnr_only", ""),
                        "auc_dist_only": metrics.get("auc_dist_only") or "",
                        "macro_auc": metrics["macro_auc"],
                        "run_name": run,
                    }
                )
            rows_a1[-1]["memory_auc_gain"] = pair[1] - pair[0]
            rows_a1[-2]["memory_auc_gain"] = pair[1] - pair[0]
    _write_csv(output / "A1.csv", rows_a1)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    labels_a1 = [f"{r['dataset'].title()} {r['variant'].title()}" for r in rows_a1[::2]]
    positions = np.arange(len(labels_a1))
    off_auc = [rows_a1[index]["auc"] * 100 for index in range(0, len(rows_a1), 2)]
    on_auc = [rows_a1[index]["auc"] * 100 for index in range(1, len(rows_a1), 2)]
    ax.bar(positions - 0.18, off_auc, width=0.36, label="No memory")
    ax.bar(positions + 0.18, on_auc, width=0.36, label="Memory")
    ax.set_xticks(positions, labels_a1)
    ax.set(ylabel="Frame-level ROC AUC (%)", title="A1: memory on/off at Level A")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "A1_auc.png", dpi=160)
    plt.close(fig)

    # A9: report the score decomposition saved by every Level A run.
    rows_a9 = []
    for path in sorted(results_root.glob("*_e2_s2020/metrics.json")):
        metrics = json.loads(path.read_text())
        rows_a9.append(
            {
                "dataset": metrics["dataset"],
                "variant": metrics["variant"],
                "use_memory": metrics["use_memory"],
                "seed": metrics["seed"],
                "epochs": 2,
                "auc_psnr_only": metrics["auc_psnr_only"],
                "auc_dist_only": metrics["auc_dist_only"],
                "auc_fused": metrics["auc"],
                "run_name": path.parent.name,
            }
        )
    _write_csv(output / "A9.csv", rows_a9)
    selected = [row for row in rows_a9 if row["use_memory"]]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    labels_a9 = [f"{r['dataset'].title()} {r['variant'].title()}" for r in selected]
    positions = np.arange(len(labels_a9))
    width = 0.24
    for shift, key, label, color in (
        (-width, "auc_psnr_only", "PSNR only", "#4472C4"),
        (0, "auc_dist_only", "Distance only", "#ED7D31"),
        (width, "auc_fused", "Fused", "#70AD47"),
    ):
        ax.bar(positions + shift, [100 * row[key] for row in selected], width, label=label, color=color)
    ax.set_xticks(positions, labels_a9)
    ax.set(ylabel="Frame-level ROC AUC (%)", title="A9: score decomposition (memory models)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "A9_auc.png", dpi=160)
    plt.close(fig)

    # A4: fixed lambda sweep on the Ped2 prediction-with-memory Level A scores.
    run = "ped2_pred_mem_e2_s2020"
    archive = np.load(results_root / run / "scores.npz", allow_pickle=False)
    names = sorted({key.split("__", 1)[0] for key in archive.files if "__psnr" in key})
    raw = {name: archive[f"{name}__psnr"] for name in names}
    labels_by_video = _labels_by_video("ped2", raw, offset=4)
    all_labels = np.concatenate([labels_by_video[name] for name in names])
    rows_a4 = []
    for lam in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        per_video_scores: dict[str, np.ndarray] = {}
        for name in names:
            dist = archive[f"{name}__dist"]
            per_video_scores[name] = video_anomaly_score(raw[name], dist, lam)
        all_scores = np.concatenate([per_video_scores[name] for name in names])
        per_video_pairs = {
            name: (labels_by_video[name], per_video_scores[name]) for name in names
        }
        auc, macro_auc = _auc_row(all_labels, all_scores, per_video_pairs)
        rows_a4.append(
            {
                "setting": f"lambda_{lam:.1f}",
                "lambda": lam,
                "seed": 2020,
                "auc": auc,
                "macro_auc": macro_auc,
                "epochs": 2,
                "run_name": run,
                "selection_note": "prespecified sweep; evaluated on test set",
            }
        )
    _write_csv(output / "A4.csv", rows_a4)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot([r["lambda"] for r in rows_a4], [100 * r["auc"] for r in rows_a4], marker="o")
    ax.axvline(0.6, color="black", linestyle="--", label="paper default λ=0.6")
    ax.set(xlabel="PSNR weight λ", ylabel="Frame-level ROC AUC (%)", title="Ped2 prediction score-weight sweep")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "A4_auc.png", dpi=160)
    plt.close(fig)

    # E2: per-video smoothing sweep of the fixed global score, Ped2 prediction.
    base_scores = {name: archive[f"{name}__score"] for name in names}
    rows_e2 = []
    cases: list[tuple[str, str, float, Any]] = [("gaussian", "sigma", value, lambda x, v=value: smooth_gaussian(x, v)) for value in (0, 1, 2, 3, 5)]
    cases += [("ema", "alpha", value, lambda x, v=value: smooth_ema(x, v)) for value in (1.0, 0.5, 0.3, 0.1)]
    for method, parameter, value, smoother in cases:
        per_video_scores = {name: smoother(base_scores[name]) for name in names}
        all_scores = np.concatenate([per_video_scores[name] for name in names])
        per_video_pairs = {
            name: (labels_by_video[name], per_video_scores[name]) for name in names
        }
        auc, macro_auc = _auc_row(all_labels, all_scores, per_video_pairs)
        rows_e2.append(
            {
                "method": method,
                "parameter": parameter,
                "value": value,
                "seed": 2020,
                "auc": auc,
                "macro_auc": macro_auc,
                "run_name": run,
                "causal": method == "ema",
                "selection_note": "prespecified sweep; evaluated on test set",
            }
        )
    _write_csv(output / "E2.csv", rows_e2)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for method in ("gaussian", "ema"):
        subset = [row for row in rows_e2 if row["method"] == method]
        ax.plot([row["value"] for row in subset], [100 * row["auc"] for row in subset], marker="o", label=f"{method} ({'non-causal' if method == 'gaussian' else 'causal'})")
    ax.set(xlabel="Smoothing parameter (sigma or alpha)", ylabel="Frame-level ROC AUC (%)", title="Ped2 prediction temporal smoothing")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "E2_auc.png", dpi=160)
    plt.close(fig)

    # E12: equally weighted and 0.7/0.3 per-video score ensembles.
    rows_e12 = []
    for dataset in ("ped2", "avenue"):
        for memory_label in ("mem", "nomem"):
            pred_run = f"{dataset}_pred_{memory_label}_e2_s2020"
            recon_run = f"{dataset}_recon_{memory_label}_e2_s2020"
            pred_npz = np.load(results_root / pred_run / "scores.npz", allow_pickle=False)
            recon_npz = np.load(results_root / recon_run / "scores.npz", allow_pickle=False)
            pred_names = sorted({key.split("__", 1)[0] for key in pred_npz.files if key.endswith("__score")})
            offset = 4
            y = pred_npz["labels"]
            for pred_weight in (0.5, 0.7):
                scores = []
                start = 0
                video_pairs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
                for name in pred_names:
                    pred_score = pred_npz[f"{name}__score"]
                    recon_score = recon_npz[f"{name}__score"][offset:]
                    if len(pred_score) != len(recon_score):
                        raise ValueError(f"Score lengths do not align for {dataset}/{name}.")
                    fused = pred_weight * pred_score + (1.0 - pred_weight) * recon_score
                    video_labels = y[start : start + len(fused)]
                    start += len(fused)
                    scores.append(fused)
                    video_pairs[name] = (video_labels, fused)
                all_scores = np.concatenate(scores)
                auc, macro_auc = _auc_row(y, all_scores, video_pairs)
                rows_e12.append(
                    {
                        "dataset": dataset,
                        "memory": memory_label,
                        "prediction_weight": pred_weight,
                        "reconstruction_weight": 1.0 - pred_weight,
                        "auc": auc,
                        "macro_auc": macro_auc,
                        "scored_frames": len(y),
                        "run_name": f"{pred_run}+{recon_run}",
                    }
                )
    _write_csv(output / "E12.csv", rows_e12)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    labels = [f"{r['dataset']} {r['memory']} {r['prediction_weight']:.1f}/{r['reconstruction_weight']:.1f}" for r in rows_e12]
    ax.bar(labels, [100 * row["auc"] for row in rows_e12], color="#4472C4")
    ax.set(ylabel="Frame-level ROC AUC (%)", title="Reconstruction/prediction score ensemble")
    ax.tick_params(axis="x", rotation=25, labelsize=9)
    fig.tight_layout()
    fig.savefig(output / "E12_auc.png", dpi=160)
    plt.close(fig)

    print(json.dumps({"A1": rows_a1, "A4": rows_a4, "A9": rows_a9, "E2": rows_e2, "E12": rows_e12}, indent=2, allow_nan=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    args = parser.parse_args()
    score_ablations(args.results_root)


if __name__ == "__main__":
    main()
