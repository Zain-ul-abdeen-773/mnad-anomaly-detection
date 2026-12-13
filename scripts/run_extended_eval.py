"""Run policy and spatial-score comparisons for one saved checkpoint."""

from __future__ import annotations

import argparse
import csv
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

from src.evaluate import evaluate_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, default=Path("dataset"))
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []

    default_metrics_path = Path("results") / args.checkpoint.parent.name / "metrics.json"
    for name, update, reset in (
        ("gated_update", True, False),
        ("no_update", False, False),
        ("reset_per_video", True, True),
    ):
        if name == "gated_update" and default_metrics_path.is_file():
            metrics = json.loads(default_metrics_path.read_text(encoding="utf-8"))
        else:
            metrics = evaluate_checkpoint(
                args.checkpoint,
                args.dataset_root,
                args.labels,
                output_dir=args.output / "A5_runs" / name,
                allow_memory_update=update,
                reset_per_video=reset,
            )
        rows.append({"policy": name, "auc": metrics["auc"],
                     "macro_auc": metrics["macro_auc"],
                     "scored_frames": metrics["scored_frames"]})
    with (args.output / "A5.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    figure, axis = plt.subplots(figsize=(6, 4))
    axis.bar([row["policy"] for row in rows], [row["auc"] for row in rows],
             color="#4472C4")
    axis.set(ylabel="Ped2 frame AUC", ylim=(0, 1), title="Test-time memory update policy")
    axis.tick_params(axis="x", labelrotation=18)
    figure.tight_layout()
    figure.savefig(args.output / "A5_auc.png", dpi=160)
    plt.close(figure)

    spatial_rows = []
    for mode in ("global", "local", "mixed"):
        if mode == "global" and default_metrics_path.is_file():
            metrics = json.loads(default_metrics_path.read_text(encoding="utf-8"))
        else:
            metrics = evaluate_checkpoint(
                args.checkpoint,
                args.dataset_root,
                args.labels,
                output_dir=args.output / "E1_runs" / mode,
                score_mode=mode,
                patch=32,
                stride=16,
                topk_fraction=0.10,
            )
        spatial_rows.append({"score_mode": mode, "patch": 32, "stride": 16,
                             "topk_fraction": 0.10, "auc": metrics["auc"],
                             "macro_auc": metrics["macro_auc"]})
    with (args.output / "E1.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(spatial_rows[0]))
        writer.writeheader()
        writer.writerows(spatial_rows)
    figure, axis = plt.subplots(figsize=(6, 4))
    axis.bar([row["score_mode"] for row in spatial_rows],
             [row["auc"] for row in spatial_rows], color="#70AD47")
    axis.set(ylabel="Ped2 frame AUC", ylim=(0, 1),
             title="Global and spatial-local scoring (32/16, top 10%)")
    figure.tight_layout()
    figure.savefig(args.output / "E1_auc.png", dpi=160)
    plt.close(figure)
    print(f"Wrote {args.output / 'A5.csv'} and {args.output / 'E1.csv'}")


if __name__ == "__main__":
    main()
