"""Temporal score smoothing and causal persistence alerts."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d


def smooth_gaussian(scores: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    """Offline, non-causal smoothing; future frames contribute to each score."""
    values = np.asarray(scores, dtype=np.float64)
    if sigma < 0:
        raise ValueError("sigma must be non-negative.")
    if sigma == 0:
        return values.copy()
    return gaussian_filter1d(values, sigma=sigma, mode="nearest")


def smooth_ema(scores: np.ndarray, alpha: float = 0.3) -> np.ndarray:
    """Causal exponential smoothing using current and past observations only."""
    values = np.asarray(scores, dtype=np.float64)
    if not 0.0 < alpha <= 1.0:
        raise ValueError("alpha must be in (0,1].")
    if values.size == 0:
        return values.copy()
    output = np.empty_like(values)
    previous = values[0]
    for index, value in enumerate(values):
        previous = alpha * value + (1.0 - alpha) * previous
        output[index] = previous
    return output


def persistence_alerts(
    scores: np.ndarray,
    threshold: float,
    k: int = 5,
    release: float | None = None,
    cooldown: int = 0,
) -> list[tuple[int, int, int]]:
    """Return (start, raised_at, end) intervals after k consecutive high scores."""
    values = np.asarray(scores, dtype=np.float64).reshape(-1)
    if k < 1 or cooldown < 0:
        raise ValueError("k must be positive and cooldown non-negative.")
    release_threshold = 0.8 * threshold if release is None else release
    if release_threshold > threshold:
        raise ValueError("release threshold should not exceed the alert threshold.")
    alerts: list[tuple[int, int, int]] = []
    consecutive = 0
    active = False
    start = raised_at = 0
    last_end = -cooldown - 1
    for index, score in enumerate(values):
        if not active:
            consecutive = consecutive + 1 if score >= threshold else 0
            if consecutive >= k and index - last_end > cooldown:
                active = True
                start = index - k + 1
                raised_at = index
        elif score < release_threshold:
            alerts.append((start, raised_at, index - 1))
            active = False
            consecutive = 0
            last_end = index - 1
    if active:
        alerts.append((start, raised_at, len(values) - 1))
    return alerts


def threshold_from_normal(
    calibration_scores: np.ndarray, percentile: float = 99.5
) -> float:
    """Calibrate an alert threshold using normal-only scores."""
    values = np.asarray(calibration_scores, dtype=np.float64).reshape(-1)
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("Calibration scores must be a non-empty finite array.")
    if not 0.0 <= percentile <= 100.0:
        raise ValueError("percentile must be in [0,100].")
    return float(np.percentile(values, percentile))
