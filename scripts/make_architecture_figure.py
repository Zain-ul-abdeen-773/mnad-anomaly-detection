"""Render the project-level MNAD method overview for the report."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def main() -> None:
    output = Path("report/figures/architecture.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(12, 4.5))
    axis.set(xlim=(0, 12), ylim=(0, 5))
    axis.axis("off")
    boxes = [
        (0.2, 2.0, 1.7, 1.0, "4 context\nframes"),
        (2.4, 2.0, 1.6, 1.0, "CNN\nencoder"),
        (4.5, 2.0, 1.7, 1.0, "Query\nfeatures"),
        (6.7, 2.0, 1.7, 1.0, "Memory\nread + assign"),
        (9.0, 2.0, 1.6, 1.0, "CNN\ndecoder"),
        (10.9, 2.0, 1.0, 1.0, "Next\nframe"),
    ]
    for x, y, width, height, label in boxes:
        patch = FancyBboxPatch((x, y), width, height,
                               boxstyle="round,pad=0.08,rounding_size=0.08",
                               facecolor="#e9f1fb", edgecolor="#315b86", linewidth=1.5)
        axis.add_patch(patch)
        axis.text(x + width / 2, y + height / 2, label, ha="center", va="center", fontsize=10)
    for left, right in ((1.9, 2.4), (4.0, 4.5), (6.2, 6.7), (8.4, 9.0), (10.6, 10.9)):
        axis.add_patch(FancyArrowPatch((left, 2.5), (right, 2.5), arrowstyle="-|>",
                                       mutation_scale=12, color="#315b86", linewidth=1.5))
    axis.text(7.55, 1.25, "soft assignment weights", ha="center", fontsize=9, color="#444444")
    axis.add_patch(FancyArrowPatch((7.55, 1.55), (7.55, 1.95), arrowstyle="-|>",
                                   mutation_scale=11, color="#315b86"))
    axis.text(5.25, 3.65, "training: prediction loss + compactness + separateness",
              ha="center", fontsize=10, color="#333333")
    axis.text(5.25, 0.45, "test score: normalized prediction error + memory distance",
              ha="center", fontsize=10, color="#333333")
    axis.text(11.35, 0.45, "frame anomaly score", ha="center", fontsize=9)
    figure.tight_layout()
    figure.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(figure)
    print(output)


if __name__ == "__main__":
    main()
