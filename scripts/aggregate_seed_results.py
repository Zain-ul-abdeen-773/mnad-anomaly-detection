"""Aggregate Ped2 prediction AUC across the three recorded training seeds."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("results/ablations"))
    args = parser.parse_args()
    rows = []
    for memory in (True, False):
        label = "mem" if memory else "nomem"
        values = []
        for seed in (2020, 2021, 2022):
            suffix = f"e2_s{seed}" if seed == 2020 else f"s{seed}"
            run = f"ped2_pred_{label}_{suffix}"
            path = args.results / run / "metrics.json"
            metrics = json.loads(path.read_text(encoding="utf-8"))
            values.append(float(metrics["auc"]))
            rows.append({"memory": memory, "seed": seed,
                         "run": run, "frame_auc": metrics["auc"],
                         "macro_auc": metrics["macro_auc"],
                         # Section 9.1 schema columns (run is kept for older readers).
                         "dataset": "ped2", "variant": "pred", "epochs": 2,
                         "auc": metrics["auc"],
                         "auc_psnr_only": metrics.get("auc_psnr_only", ""),
                         "auc_dist_only": metrics.get("auc_dist_only") or "",
                         "run_name": run})
        rows.append({"memory": memory, "seed": "mean±std",
                     "run": "three seed summary",
                     "frame_auc": f"{np.mean(values):.6f} ± {np.std(values, ddof=1):.6f}",
                     "macro_auc": ""})
    args.output.mkdir(parents=True, exist_ok=True)
    csv_path = args.output / "A8.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), restval="")
        writer.writeheader()
        writer.writerows(rows)
    figure, axis = plt.subplots(figsize=(6, 4))
    for memory, label, color in ((True, "Memory", "#4472C4"), (False, "No memory", "#ED7D31")):
        vals = [float(row["frame_auc"]) for row in rows
                if row["memory"] == memory and isinstance(row["frame_auc"], (int, float))]
        axis.scatter([0, 1, 2], vals, label=label, color=color)
        axis.plot([0, 1, 2], vals, alpha=0.6, color=color)
    axis.set(xticks=[0, 1, 2], xticklabels=["2020", "2021", "2022"],
             xlabel="Training seed", ylabel="Ped2 frame AUC", ylim=(0, 1),
             title="Ped2 prediction seed sensitivity (two epochs per seed)")
    axis.legend()
    figure.tight_layout()
    figure.savefig(args.output / "A8_auc.png", dpi=160)
    plt.close(figure)
    print(csv_path)


if __name__ == "__main__":
    main()
