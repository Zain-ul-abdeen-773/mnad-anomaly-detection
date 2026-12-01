import numpy as np

from src.eval.metrics import safe_auc
from src.eval.scores import (
    align_labels,
    minmax,
    psnr_from_mse,
    regular_score,
    video_anomaly_score,
)


def test_minmax_constant_video_is_finite():
    result = minmax(np.ones(5))
    assert np.isfinite(result).all()
    np.testing.assert_array_equal(result, np.zeros(5))


def test_prediction_label_offset_is_applied_per_video():
    labels = np.arange(12)
    aligned = align_labels(labels, [6, 6], offset=2)
    np.testing.assert_array_equal(aligned, [2, 3, 4, 5, 8, 9, 10, 11])


def test_label_alignment_rejects_wrong_total_and_offset():
    import pytest

    with pytest.raises(ValueError, match="does not match"):
        align_labels(np.zeros(4), [3, 3], offset=1)
    with pytest.raises(ValueError, match="non-negative"):
        align_labels(np.zeros(4), [4], offset=-1)


def test_anomaly_score_direction_and_perfect_auc():
    psnr = np.array([10.0, 9.0, 2.0, 1.0])
    score = video_anomaly_score(psnr, None, lam=0.6)
    assert safe_auc(np.array([0, 0, 1, 1]), score) == 1.0


def test_memory_distance_increases_anomaly_score_and_checks_input_lengths():
    import pytest

    psnr = np.array([4.0, 4.0, 4.0])
    score = video_anomaly_score(psnr, np.array([0.0, 1.0, 2.0]), lam=0.5)
    np.testing.assert_allclose(score, [0.0, 0.5, 1.0], atol=1e-8)
    with pytest.raises(ValueError, match="equal length"):
        video_anomaly_score(psnr, np.array([1.0]), lam=0.5)
    with pytest.raises(ValueError, match=r"\[0,1\]"):
        video_anomaly_score(psnr, None, lam=1.5)


def test_psnr_has_finite_value_for_exact_reconstruction():
    result = psnr_from_mse(0.0)
    assert np.isfinite(result)
    assert result > 90.0


def test_regular_score_is_zero_for_identical_tensors():
    import torch

    image = torch.zeros(1, 3, 4, 4)
    assert regular_score(image, image) == 0.0


def test_random_scores_have_near_chance_auc():
    rng = np.random.default_rng(2020)
    labels = np.tile([0, 1], 500)
    scores = rng.random(len(labels))
    assert abs(safe_auc(labels, scores) - 0.5) < 0.1


def test_auc_is_undefined_for_single_class_and_rejects_mismatched_shapes():
    import pytest

    assert safe_auc(np.zeros(5), np.arange(5)) is None
    with pytest.raises(ValueError, match="mismatch"):
        safe_auc(np.zeros(2), np.zeros(3))
