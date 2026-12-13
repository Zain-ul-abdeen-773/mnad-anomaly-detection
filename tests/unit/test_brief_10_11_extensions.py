"""Brief Sections 10-11: extensions checked against the brief's own reference code.

The brief prints reference implementations of ``persistence_alerts`` (11.2) and
``alert_metrics`` (11.4). They are copied below verbatim, apart from formatting,
and our implementations must agree with them on thousands of random score
sequences. The other tests pin the properties the brief asks each extension
to have.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.eval.scores import psnr_from_mse, video_anomaly_score
from src.ext.adaptive_threshold import (
    alert_metrics,
    binary_runs,
    mean_std_threshold,
    percentile_threshold,
)
from src.ext.local_score import local_psnr, topk_mean
from src.ext.localize import localize
from src.ext.online_score import ScoreCalibration
from src.ext.persistence import persistence_alerts, smooth_ema, smooth_gaussian
from src.ext.robustness import perturb_frame
from src.models.mnad import MNAD


# Reference code from the brief, Section 11.2 and Section 11.4 ---------------------------
def brief_persistence_alerts(scores, thr, k=5, release=None, cooldown=0):
    release = 0.8 * thr if release is None else release
    alerts, run, active, start, last_end = [], 0, False, 0, -10**9
    raised = 0
    for t, s in enumerate(scores):
        if not active:
            run = run + 1 if s >= thr else 0
            if run >= k and t - last_end >= cooldown:
                active, start, raised = True, t - k + 1, t
        elif s < release:
            alerts.append((start, raised, t - 1))
            active, run, last_end = False, 0, t
    if active:
        alerts.append((start, raised, len(scores) - 1))
    return alerts


def brief_runs(labels):
    out, start = [], 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            out.append((start, i - 1, int(labels[start])))
            start = i
    return out


def brief_alert_metrics(alerts, labels, fps):
    labels = np.asarray(labels)
    abn = [(a, b) for a, b, v in brief_runs(labels) if v == 1]

    def hit(a, b, c, d):
        return a <= d and c <= b

    false_alerts = [al for al in alerts if not any(hit(al[0], al[2], a, b) for a, b in abn)]
    detected = sum(any(hit(al[0], al[2], a, b) for al in alerts) for a, b in abn)
    normal_hours = float((labels == 0).sum()) / fps / 3600.0
    return {"false_alarms": len(false_alerts), "normal_hours": normal_hours,
            "events": len(abn), "events_detected": detected}


def random_sequence(rng: np.random.Generator, length: int) -> np.ndarray:
    """Piecewise-constant levels plus noise: produces runs, dips and re-arms."""
    levels = rng.random(rng.integers(1, min(12, length) + 1))
    blocks = np.sort(rng.choice(np.arange(1, length), len(levels) - 1, replace=False)) if len(levels) > 1 else []
    base = np.concatenate([np.full(n, level) for n, level in
                           zip(np.diff([0, *blocks, length]), levels)])
    return base + rng.normal(0, 0.08, length)


# 11.2 persistence ------------------------------------------------------------------------
def test_persistence_equals_the_brief_reference_on_random_sequences():
    rng = np.random.default_rng(11)
    for _ in range(3000):
        scores = random_sequence(rng, int(rng.integers(2, 120)))
        threshold = float(rng.uniform(0.2, 0.9))
        k = int(rng.integers(1, 9))
        cooldown = int(rng.integers(0, 6))
        release = None if rng.random() < 0.5 else float(threshold * rng.uniform(0.3, 1.0))
        assert persistence_alerts(scores, threshold, k, release, cooldown) == \
            brief_persistence_alerts(scores, threshold, k, release, cooldown)


def test_persistence_latency_is_k_minus_one_frames():
    rng = np.random.default_rng(12)
    for _ in range(500):
        scores = random_sequence(rng, 80)
        k = int(rng.integers(1, 9))
        for start, raised, end in persistence_alerts(scores, 0.5, k):
            assert raised - start == k - 1
            assert start <= raised <= end
            assert (scores[start:raised + 1] >= 0.5).all()


def test_persistence_suppresses_short_spikes_that_a_plain_threshold_would_fire_on():
    scores = np.zeros(100)
    scores[[10, 30, 31, 50, 51, 52]] = 1.0
    scores[70:80] = 1.0
    assert len(persistence_alerts(scores, 0.5, k=1)) == 4
    assert persistence_alerts(scores, 0.5, k=5) == [(70, 74, 79)]


# 11.4 alert metrics ----------------------------------------------------------------------
def test_alert_metrics_equals_the_brief_reference_on_random_inputs():
    rng = np.random.default_rng(13)
    for _ in range(2000):
        length = int(rng.integers(5, 150))
        labels = (random_sequence(rng, length) > 0.6).astype(int)
        alerts = persistence_alerts(random_sequence(rng, length), 0.6, int(rng.integers(1, 6)))
        fps = float(rng.choice([15.0, 25.0, 30.0]))
        ours = alert_metrics(alerts, labels, fps)
        reference = brief_alert_metrics(alerts, labels, fps)
        for key, value in reference.items():
            assert ours[key] == pytest.approx(value, abs=0)
        if ours["normal_hours"] > 0:
            assert ours["false_alarms_per_hour"] == pytest.approx(ours["false_alarms"] / ours["normal_hours"])


def test_binary_runs_equals_the_brief_reference_and_rejects_non_binary_labels():
    rng = np.random.default_rng(14)
    for _ in range(500):
        labels = rng.integers(0, 2, int(rng.integers(1, 60)))
        assert binary_runs(labels) == brief_runs(labels)
    with pytest.raises(ValueError):
        binary_runs(np.array([0, 2, 1]))


def test_alert_metrics_example_from_the_brief_scale_warning():
    # "One false alarm in 6 minutes is already about 10 FA/h."
    labels = np.zeros(25 * 360, dtype=int)
    labels[100:200] = 1
    metrics = alert_metrics([(5000, 5010, 5020)], labels, fps=25)
    assert metrics["false_alarms"] == 1
    assert metrics["false_alarms_per_hour"] == pytest.approx(10.0, rel=0.03)


# 10 E2 smoothing -------------------------------------------------------------------------
def test_ema_matches_the_recurrence_and_is_causal():
    rng = np.random.default_rng(15)
    values = rng.random(200)
    smoothed = smooth_ema(values, 0.3)
    expected, previous = [], values[0]
    for value in values:
        previous = 0.3 * value + 0.7 * previous
        expected.append(previous)
    np.testing.assert_allclose(smoothed, expected)
    changed = values.copy()
    changed[150:] = 5.0
    np.testing.assert_array_equal(smooth_ema(changed, 0.3)[:150], smoothed[:150])


def test_gaussian_smoothing_is_non_causal_and_must_not_be_used_online():
    values = np.zeros(50)
    future = values.copy()
    future[30] = 1.0
    difference = smooth_gaussian(future, 2.0) - smooth_gaussian(values, 2.0)
    assert difference[27] > 0        # frame 27 already "sees" the spike at frame 30


# 11.3 causal calibration -----------------------------------------------------------------
def test_calibrated_score_is_clipped_to_zero_one_and_reduces_to_the_fused_formula():
    calibration = ScoreCalibration(20.0, 40.0, 0.1, 0.5, 0.6)
    assert calibration.score(100.0, 0.0) == 0.0
    assert calibration.score(0.0, 10.0) == 1.0
    assert calibration.score(30.0, 0.3) == pytest.approx(0.6 * 0.5 + 0.4 * 0.5)
    assert calibration.score(25.0, None) == pytest.approx(0.75)
    with pytest.raises(ValueError):
        ScoreCalibration(40.0, 20.0, 0.1, 0.5).score(30.0, 0.2)


def test_calibrated_and_minmax_scores_agree_when_bounds_equal_the_video_extremes():
    rng = np.random.default_rng(16)
    psnr, dist = rng.normal(30, 3, 100), rng.random(100)
    calibration = ScoreCalibration(psnr.min(), psnr.max(), dist.min(), dist.max(), 0.6)
    online = np.array([calibration.score(p, d) for p, d in zip(psnr, dist)])
    np.testing.assert_allclose(online, video_anomaly_score(psnr, dist, 0.6), atol=1e-6)


def test_thresholds_come_from_normal_scores_only():
    normal = np.arange(1001) / 1000
    assert percentile_threshold(normal, 99.5) == pytest.approx(0.995)
    assert mean_std_threshold(normal, 3.0) == pytest.approx(normal.mean() + 3 * normal.std())
    for bad in (np.array([]), np.array([0.1, np.nan])):
        with pytest.raises(ValueError):
            percentile_threshold(bad)


# E1 local score --------------------------------------------------------------------------
def test_local_psnr_with_a_full_frame_patch_equals_the_global_psnr():
    rng = torch.Generator().manual_seed(17)
    output = torch.rand(1, 3, 64, 64, generator=rng) * 2 - 1
    target = torch.rand(1, 3, 64, 64, generator=rng) * 2 - 1
    mse = float((((output + 1) / 2 - (target + 1) / 2) ** 2).mean())
    assert local_psnr(output, target, patch=64, stride=64) == pytest.approx(psnr_from_mse(mse), rel=1e-5)


def test_local_psnr_finds_a_small_bad_region_the_global_psnr_dilutes():
    target = torch.zeros(1, 3, 64, 64)
    output = target.clone()
    output[..., 8:24, 8:24] = 1.0
    mse = float((((output + 1) / 2 - (target + 1) / 2) ** 2).mean())
    assert local_psnr(output, target, patch=16, stride=8) < psnr_from_mse(mse) - 10


def test_topk_mean_with_fraction_one_is_the_plain_mean_and_small_fraction_is_the_max():
    values = torch.arange(100, dtype=torch.float32).reshape(10, 10)
    assert topk_mean(values, 1.0) == pytest.approx(float(values.mean()))
    assert topk_mean(values, 0.001) == 99.0


# 11.5 localisation -----------------------------------------------------------------------
def box_iou(first, second) -> float:
    ax1, ay1, ax2, ay2 = first
    bx1, by1, bx2, by2 = second
    inter = max(0, min(ax2, bx2) - max(ax1, bx1)) * max(0, min(ay2, by2) - max(ay1, by1))
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union


@pytest.mark.parametrize("box", [(40, 60, 120, 140), (150, 20, 230, 90), (10, 170, 70, 250)])
def test_localize_recovers_a_planted_region_with_iou_above_0_6(box):
    error = np.random.default_rng(18).random((256, 256)).astype(np.float32) * 0.05
    x1, y1, x2, y2 = box
    error[y1:y2, x1:x2] += 1.0
    result = localize(error, (256, 256), padding=0.0)
    assert result["confident"] is True
    assert box_iou(result["box"], box) > 0.6


def test_localize_scales_the_box_to_the_source_resolution():
    error = np.zeros((256, 256), dtype=np.float32)
    error[64:128, 64:128] = 1.0
    small = localize(error, (256, 256), padding=0.0)["box"]
    large = localize(error, (480, 640), padding=0.0)["box"]
    assert large == pytest.approx((small[0] * 2.5, small[1] * 1.875, small[2] * 2.5, small[3] * 1.875), abs=3)


# E4 robustness ---------------------------------------------------------------------------
@pytest.mark.parametrize("kind,levels", [("noise", (0.02, 0.05, 0.10)), ("brightness", (1.2, 1.5)),
                                         ("blur", (3, 5, 9)), ("jpeg", (70, 40, 20))])
def test_perturbation_strength_grows_with_its_level(kind, levels):
    image = np.random.default_rng(19).integers(0, 256, (64, 64, 3), dtype=np.uint8)
    original = image.copy()
    changes = [np.abs(perturb_frame(image, kind, level, seed=0).astype(int) - image).mean()
               for level in levels]
    np.testing.assert_array_equal(image, original)               # input untouched
    assert all(a < b for a, b in zip(changes, changes[1:])), changes


def test_brightness_dimming_and_identity():
    image = np.full((8, 8, 3), 100, dtype=np.uint8)
    assert (perturb_frame(image, "brightness", 0.6, 0) == 60).all()
    np.testing.assert_array_equal(perturb_frame(image, "brightness", 1.0, 0), image)


# E9 ONNX parity --------------------------------------------------------------------------
@pytest.mark.slow
def test_onnx_export_matches_pytorch_within_1e_3(tmp_path):
    ort = pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    from scripts.export_onnx import ExportWrapper

    torch.manual_seed(20)
    model = MNAD(variant="pred", use_memory=True).eval()
    wrapper = ExportWrapper(model)
    window = torch.rand(1, 12, 256, 256) * 2 - 1
    with torch.no_grad():
        expected = wrapper(window)
    path = tmp_path / "mnad.onnx"
    torch.onnx.export(wrapper, window, path, opset_version=17,
                      input_names=["x"], output_names=["out", "dist_map"])
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    actual = session.run(["out", "dist_map"], {"x": window.numpy()})
    for reference, exported in zip(expected, actual):
        assert np.abs(reference.numpy() - exported).max() < 1e-3
