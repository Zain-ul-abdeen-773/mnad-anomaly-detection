"""Plot helpers for score curves and generated experiment tables."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_video_scores(
    scores: np.ndarray,
    labels: np.ndarray | None,
    output_path: str | Path,
    threshold: float | None = None,
) -> None:
    """Save an explicitly labeled per-frame score plot."""
    figure, axis = plt.subplots(figsize=(12, 4))
    axis.plot(np.arange(len(scores)), scores, label="Anomaly score")
    if labels is not None:
        axis.fill_between(
            np.arange(len(labels)),
            0,
            1,
            where=np.asarray(labels).astype(bool),
            transform=axis.get_xaxis_transform(),
            alpha=0.15,
            color="red",
            label="Abnormal ground truth",
        )
    if threshold is not None:
        axis.axhline(threshold, color="darkorange", linestyle="--", label="Threshold")
    axis.set_xlabel("Frame index")
    axis.set_ylabel("Anomaly score (unitless)")
    axis.set_title("Per-video anomaly scores")
    axis.legend(loc="best")
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)
