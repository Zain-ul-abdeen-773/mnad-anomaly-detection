"""Dataset and per-video anomaly-detection metrics."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def safe_auc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    """Return ROC AUC, or None when a valid two-class AUC is undefined."""
    y = np.asarray(labels).reshape(-1)
    values = np.asarray(scores).reshape(-1)
    if len(y) != len(values):
        raise ValueError(f"Label/score length mismatch: {len(y)} != {len(values)}")
    if len(np.unique(y)) < 2:
        return None
    return float(roc_auc_score(y, values))


def per_video_auc(
    labels_by_video: dict[str, np.ndarray],
    scores_by_video: dict[str, np.ndarray],
) -> dict[str, float | None]:
    """Compute AUC only where each video contains both classes."""
    return {
        name: safe_auc(labels_by_video[name], scores_by_video[name])
        for name in scores_by_video
    }


def macro_auc(video_auc: dict[str, float | None]) -> float | None:
    """Average defined per-video AUCs, returning None when none are defined."""
    valid = [value for value in video_auc.values() if value is not None]
    return float(np.mean(valid)) if valid else None
