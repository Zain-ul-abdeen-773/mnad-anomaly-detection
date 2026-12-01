import numpy as np

from src.ext.adaptive_threshold import alert_metrics
from src.ext.localize import localize
from src.ext.persistence import persistence_alerts, smooth_ema


def test_ema_is_causal_and_keeps_first_observation():
    result = smooth_ema(np.array([1.0, 0.0, 0.0]), alpha=0.5)
    np.testing.assert_allclose(result, [1.0, 0.5, 0.25])


def test_persistence_requires_consecutive_high_scores():
    alerts = persistence_alerts(
        np.array([0.0, 0.8, 0.9, 0.2, 0.9, 0.95, 0.9]), threshold=0.8, k=3
    )
    assert alerts == [(4, 6, 6)]


def test_empty_localization_falls_back_to_full_frame():
    result = localize(np.zeros((32, 32), dtype=np.float32), (240, 360))
    assert result == {"box": (0, 0, 360, 240), "confident": False}


def test_localization_finds_a_large_error_region():
    error = np.zeros((128, 128), dtype=np.float32)
    error[40:80, 45:85] = 1.0
    result = localize(error, (128, 128), blur_sigma=1, min_area=100)
    x1, y1, x2, y2 = result["box"]
    intersection = max(0, min(x2, 85) - max(x1, 45)) * max(
        0, min(y2, 80) - max(y1, 40)
    )
    union = (x2 - x1) * (y2 - y1) + 40 * 40 - intersection
    assert result["confident"] is True
    assert intersection / union > 0.6


def test_alert_metrics_reports_counts_and_normal_hours():
    result = alert_metrics([(0, 1, 2), (5, 6, 7)], np.array([1, 1, 0, 0, 0, 0, 0, 0]), fps=10)
    assert result["false_alarms"] == 1
    assert result["events"] == 1
    assert result["events_detected"] == 1
