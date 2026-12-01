"""Normal-only threshold selection and operating-curve metrics."""

from __future__ import annotations

import numpy as np


def percentile_threshold(normal_scores: np.ndarray, percentile: float = 99.5) -> float:
    """Set an alert threshold from normal-only calibration scores."""
    values = np.asarray(normal_scores, dtype=np.float64).reshape(-1)
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("normal_scores must be a non-empty finite array.")
    if not 0.0 <= percentile <= 100.0:
        raise ValueError("percentile must be in [0,100].")
    return float(np.percentile(values, percentile))


def mean_std_threshold(normal_scores: np.ndarray, kappa: float = 3.0) -> float:
    """Alternative normal-only threshold: mean plus kappa standard deviations."""
    values = np.asarray(normal_scores, dtype=np.float64).reshape(-1)
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("normal_scores must be a non-empty finite array.")
    if kappa < 0:
        raise ValueError("kappa must be non-negative.")
    return float(values.mean() + kappa * values.std())


def binary_runs(labels: np.ndarray) -> list[tuple[int, int, int]]:
    """Return inclusive constant-label runs as (start,end,value)."""
    values = np.asarray(labels, dtype=np.int64).reshape(-1)
    if values.size == 0 or not np.isin(values, (0, 1)).all():
        raise ValueError("labels must be a non-empty 0/1 array.")
    runs = []
    start = 0
    for index in range(1, len(values) + 1):
        if index == len(values) or values[index] != values[start]:
            runs.append((start, index - 1, int(values[start])))
            start = index
    return runs


def alert_metrics(
    alerts: list[tuple[int, int, int]], labels: np.ndarray, fps: float
) -> dict[str, float | int]:
    """Count false alerts and detected abnormal segments for one video."""
    values = np.asarray(labels, dtype=np.int64).reshape(-1)
    if fps <= 0 or not np.isfinite(fps):
        raise ValueError("fps must be a positive finite number.")
    abnormal = [(start, end) for start, end, value in binary_runs(values) if value == 1]

    def overlaps(first_start: int, first_end: int, second_start: int, second_end: int) -> bool:
        return first_start <= second_end and second_start <= first_end

    false_alerts = [
        alert
        for alert in alerts
        if not any(
            overlaps(alert[0], alert[2], start, end) for start, end in abnormal
        )
    ]
    detected_events = sum(
        any(
            overlaps(alert[0], alert[2], start, end)
            for alert in alerts
        )
        for start, end in abnormal
    )
    normal_hours = float((values == 0).sum()) / fps / 3600.0
    false_alarms_per_hour = (
        len(false_alerts) / normal_hours if normal_hours > 0 else 0.0
    )
    return {
        "false_alarms": len(false_alerts),
        "normal_hours": normal_hours,
        "false_alarms_per_hour": false_alarms_per_hour,
        "events": len(abnormal),
        "events_detected": detected_events,
        "event_recall": detected_events / len(abnormal) if abnormal else 0.0,
    }
