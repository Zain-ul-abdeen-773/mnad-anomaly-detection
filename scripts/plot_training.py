"""Render training loss and memory-usage traces from saved CSV logs."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=Path("report/figures/training_curves.png"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    for path in args.logs:
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        epoch_rows = [row for row in rows if row["iteration"] == "epoch_end"]
        step_rows = [row for row in rows if row["iteration"] != "epoch_end"]
        label = path.stem.removeprefix("train-").removesuffix("-resume")
        axes[0].plot([int(row["epoch"]) for row in epoch_rows],
                     [float(row["loss"]) for row in epoch_rows], marker="o", label=label)
        if step_rows and any(row["max_item_share"] for row in step_rows):
            axes[1].plot([int(row["epoch"]) + int(row["iteration"]) / 10000
                          for row in step_rows],
                         [float(row["max_item_share"]) for row in step_rows],
                         alpha=0.7, label=label)
    axes[0].set(ylabel="Mean training loss", title="Saved training checkpoints")
    axes[1].set(xlabel="Epoch", ylabel="Largest memory-item share", ylim=(0, 1))
    axes[0].legend(fontsize=7)
    axes[1].legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(args.output, dpi=160)
    plt.close(figure)
    print(args.output)


if __name__ == "__main__":
    main()
