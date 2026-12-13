"""Evaluate selected saved epoch checkpoints and write an AUC-vs-epoch CSV."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.evaluate import evaluate_checkpoint


def evaluate_epochs(
    checkpoint_dir: Path,
    dataset_root: Path,
    labels: Path,
    output_csv: Path,
) -> None:
    checkpoints = sorted(checkpoint_dir.glob("epoch_*.pt"))
    if not checkpoints:
        raise FileNotFoundError(f"No epoch_*.pt checkpoints in {checkpoint_dir}")
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for checkpoint in checkpoints:
        result_dir = output_csv.parent / f"{checkpoint_dir.name}_{checkpoint.stem}"
        metrics = evaluate_checkpoint(
            checkpoint,
            dataset_root,
            labels,
            output_dir=result_dir,
        )
        rows.append(
            {
                "epoch": int(checkpoint.stem.split("_")[-1]),
                "auc": metrics["auc"],
                "checkpoint": str(checkpoint),
            }
        )
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["epoch", "auc", "checkpoint"])
        writer.writeheader()
        writer.writerows(rows)
    figure, axis = plt.subplots(figsize=(6, 4))
    axis.plot([row["epoch"] for row in rows], [row["auc"] for row in rows],
              marker="o", color="#4472C4")
    axis.set(xlabel="Training epoch", ylabel="Frame-level ROC AUC", ylim=(0, 1),
             title=f"Checkpoint AUC by epoch: {checkpoint_dir.name}")
    figure.tight_layout()
    figure.savefig(output_csv.with_suffix(".png"), dpi=160)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, default=Path("dataset"))
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    output = args.output or Path("results") / args.checkpoint_dir.name / "auc_vs_epoch.csv"
    evaluate_epochs(args.checkpoint_dir, args.dataset_root, args.labels, output)
    print(f"Wrote epoch evaluation: {output}")


if __name__ == "__main__":
    main()
