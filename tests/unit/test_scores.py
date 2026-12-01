import numpy as np

from src.eval.scores import align_labels, minmax, video_anomaly_score
from src.eval.metrics import safe_auc


def test_minmax_constant_video_is_finite():
    result = minmax(np.ones(5))
    assert np.isfinite(result).all()
    np.testing.assert_array_equal(result, np.zeros(5))


def test_prediction_label_offset_is_applied_per_video():
    labels = np.arange(12)
    aligned = align_labels(labels, [6, 6], offset=2)
    np.testing.assert_array_equal(aligned, [2, 3, 4, 5, 8, 9, 10, 11])


def test_anomaly_score_direction_and_perfect_auc():
    psnr = np.array([10.0, 9.0, 2.0, 1.0])
    score = video_anomaly_score(psnr, None, lam=0.6)
    assert safe_auc(np.array([0, 0, 1, 1]), score) == 1.0


def test_random_scores_have_near_chance_auc():
    rng = np.random.default_rng(2020)
    labels = np.tile([0, 1], 500)
    scores = rng.random(len(labels))
    assert abs(safe_auc(labels, scores) - 0.5) < 0.1
