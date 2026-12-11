import numpy as np
import pytest
import torch

from src.ext.adaptive_threshold import alert_metrics
from src.ext.local_score import local_psnr, topk_mean
from src.ext.localize import crop_from_box, localize
from src.ext.online_score import ScoreCalibration
from src.ext.persistence import (
    persistence_alerts,
    smooth_ema,
    smooth_gaussian,
    threshold_from_normal,
)
from src.ext.robustness import perturb_frame


def test_ema_is_causal_and_keeps_first_observation():
    result = smooth_ema(np.array([1.0, 0.0, 0.0]), alpha=0.5)
    np.testing.assert_allclose(result, [1.0, 0.5, 0.25])


def test_ema_prefix_is_unchanged_by_future_values():
    prefix = smooth_ema(np.array([0.2, 0.4]), alpha=0.3)
    with_future = smooth_ema(np.array([0.2, 0.4, 0.99]), alpha=0.3)
    np.testing.assert_allclose(prefix, with_future[:2])


def test_gaussian_smoothing_preserves_shape_and_handles_zero_sigma():
    scores = np.array([0.0, 1.0, 0.0])
    np.testing.assert_array_equal(smooth_gaussian(scores, sigma=0), scores)
    assert smooth_gaussian(scores, sigma=1).shape == scores.shape


def test_persistence_requires_consecutive_high_scores():
    alerts = persistence_alerts(
        np.array([0.0, 0.8, 0.9, 0.2, 0.9, 0.95, 0.9]), threshold=0.8, k=3
    )
    assert alerts == [(4, 6, 6)]


def test_persistence_hysteresis_and_final_open_alert():
    alerts = persistence_alerts(
        np.array([0.9, 0.9, 0.7, 0.75, 0.4, 0.9, 0.9]),
        threshold=0.8,
        release=0.5,
        k=2,
    )
    assert alerts == [(0, 1, 3), (5, 6, 6)]


def test_persistence_empty_input_and_invalid_arguments():
    assert persistence_alerts(np.array([]), threshold=0.5) == []
    with pytest.raises(ValueError, match="positive"):
        persistence_alerts(np.array([0.5]), threshold=0.5, k=0)
    with pytest.raises(ValueError, match="release"):
        persistence_alerts(np.array([0.5]), threshold=0.5, release=0.6)


def test_normal_only_threshold_and_online_calibrated_score():
    values = np.array([0.0, 0.1, 0.2, 0.3])
    assert threshold_from_normal(values, percentile=100) == 0.3
    calibration = ScoreCalibration(0.0, 10.0, 0.0, 2.0, score_lambda=0.5)
    assert calibration.score(psnr=10.0, distance=2.0) == 0.5
    with pytest.raises(ValueError, match="upper bound"):
        ScoreCalibration(2.0, 2.0, 0.0, 1.0).score(2.0, 0.5)


def test_local_score_handles_full_and_invalid_topk_fractions():
    distances = torch.arange(16, dtype=torch.float32).reshape(1, 4, 4)
    assert topk_mean(distances, frac=1.0) == distances.mean().item()
    with pytest.raises(ValueError, match=r"\(0,1\]"):
        topk_mean(distances, frac=0)
    image = torch.zeros(1, 3, 32, 32)
    assert local_psnr(image, image, patch=16) > 90.0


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


def test_localization_selects_stronger_component_and_scales_to_original():
    error = np.zeros((128, 128), dtype=np.float32)
    error[20:40, 20:40] = 0.5
    error[70:110, 75:115] = 1.0
    result = localize(error, (256, 512), blur_sigma=1, min_area=30)
    x1, y1, x2, y2 = result["box"]
    assert x1 > 200
    assert y1 > 100
    assert x2 <= 512 and y2 <= 256


def test_localization_rejects_small_speck_and_bad_maps():
    error = np.zeros((64, 64), dtype=np.float32)
    error[20:25, 20:25] = 1.0
    result = localize(error, (64, 64), blur_sigma=0.5, min_area=100)
    assert result["confident"] is False
    with pytest.raises(ValueError, match="2-D"):
        localize(np.zeros((3, 3, 3)), (3, 3))


def test_crop_bounds_and_empty_box_are_checked():
    image = np.zeros((10, 12, 3), dtype=np.uint8)
    crop = crop_from_box(image, (-2, 2, 8, 20))
    assert crop.shape == (8, 8, 3)
    with pytest.raises(ValueError, match="empty"):
        crop_from_box(image, (5, 5, 5, 8))


@pytest.mark.parametrize(
    ("kind", "level"),
    [("noise", 0.05), ("brightness", 0.8), ("blur", 3), ("jpeg", 70)],
)
def test_robustness_perturbations_are_deterministic(kind, level):
    image = np.full((32, 32, 3), 127, dtype=np.uint8)
    first = perturb_frame(image, kind, level, seed=7)
    second = perturb_frame(image, kind, level, seed=7)
    np.testing.assert_array_equal(first, second)
    assert first.shape == image.shape
    assert image.min() == image.max() == 127


def test_robustness_rejects_invalid_kind_and_levels():
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="Unsupported"):
        perturb_frame(image, "other", 1, seed=0)
    with pytest.raises(ValueError, match="odd"):
        perturb_frame(image, "blur", 4, seed=0)


def test_alert_metrics_reports_counts_and_normal_hours():
    result = alert_metrics([(0, 1, 2), (5, 6, 7)], np.array([1, 1, 0, 0, 0, 0, 0, 0]), fps=10)
    assert result["false_alarms"] == 1
    assert result["events"] == 1
    assert result["events_detected"] == 1
    assert result["event_recall"] == 1.0
    assert result["normal_hours"] > 0
