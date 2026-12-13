"""E1: global, local and mixed spatial scoring for one saved checkpoint.

The A5 update-policy comparison lives in ``scripts/run_a5_sweep.py``.
"""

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
    default_metrics_path = Path("results") / args.checkpoint.parent.name / "metrics.json"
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
    print(f"Wrote {args.output / 'E1.csv'}")


if __name__ == "__main__":
    main()
