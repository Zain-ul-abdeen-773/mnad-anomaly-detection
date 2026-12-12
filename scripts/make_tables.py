"""Rebuild summary CSV and plots only from metrics saved under results/."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIELDS = [
    "run_name",
    "dataset",
    "variant",
    "use_memory",
    "seed",
    "checkpoint_epoch",
    "configured_epochs",
    "auc",
    "auc_psnr_only",
    "auc_dist_only",
    "macro_auc",
    "scored_frames",
]


def collect_metrics(results_dir: Path) -> list[dict[str, Any]]:
    """Read available metrics files; missing experiments remain absent."""
    rows = []
    if not results_dir.is_dir():
        return rows
    for path in sorted(results_dir.glob("*/metrics.json")):
        with path.open(encoding="utf-8") as handle:
            metrics = json.load(handle)
        row = {field: metrics.get(field) for field in FIELDS if field != "run_name"}
        run_info_path = path.parent / "run_info.json"
        if run_info_path.is_file():
            with run_info_path.open(encoding="utf-8") as handle:
                run_info = json.load(handle)
            row["checkpoint_epoch"] = row["checkpoint_epoch"] or run_info.get(
                "epochs_done"
            )
            row["configured_epochs"] = row["configured_epochs"] or run_info.get(
                "config", {}
            ).get("epochs")
        row["run_name"] = path.parent.name
        rows.append(row)
    return rows


def write_summary(results_dir: Path) -> Path:
    rows = collect_metrics(results_dir)
    output_path = results_dir / "summary.csv"
    results_dir.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    measured = [row for row in rows if isinstance(row.get("auc"), (int, float))]
    if measured:
        figure, axis = plt.subplots(figsize=(max(8, len(measured) * 0.8), 5))
        names = [
            f"{row['dataset'].title()} {row['variant'].title()} "
            f"{'Mem' if row['use_memory'] else 'NoMem'}"
            for row in measured
        ]
        aucs = [100.0 * row["auc"] for row in measured]
        axis.bar(names, aucs, color="#4472C4")
        axis.set_ylabel("Frame-level ROC AUC (%)")
        axis.set_xlabel("Experiment run")
        axis.set_title("Measured experiment AUC (from results/metrics.json)")
        axis.tick_params(axis="x", labelrotation=30, labelsize=9)
        for label in axis.get_xticklabels():
            label.set_horizontalalignment("right")
        axis.set_ylim(0, 100)
        figure.tight_layout()
        figure.savefig(results_dir / "summary_auc.png", dpi=160)
        plt.close(figure)
    print(f"Wrote {output_path} from {len(rows)} metrics file(s).")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    write_summary(args.results_dir)


if __name__ == "__main__":
    main()
