"""Brief Sections 9-11: the retraining augmentation (E13) and the deeper analysis helpers."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from sklearn.metrics import roc_auc_score

from scripts import localisation_eval, make_analysis_figures
from scripts.deep_analysis import fast_auc
from src.ext.augment import augment_windows


def windows(batch: int = 6, channels: int = 15, size: int = 16, seed: int = 0) -> torch.Tensor:
    return torch.rand(batch, channels, size, size, generator=torch.Generator().manual_seed(seed)) * 2 - 1


# E13: photometric augmentation -----------------------------------------------------------------
def test_augmented_windows_keep_shape_dtype_and_value_range():
    x = windows()
    out = augment_windows(x, torch.Generator().manual_seed(1))
    assert out.shape == x.shape and out.dtype == x.dtype
    assert float(out.min()) >= -1.0 and float(out.max()) <= 1.0
    assert not torch.equal(out, x)


def test_the_identity_setting_leaves_the_windows_unchanged():
    x = windows()
    out = augment_windows(x, torch.Generator().manual_seed(1), brightness=(1.0, 1.0), max_noise_sigma=0.0)
    torch.testing.assert_close(out, x, atol=1e-6, rtol=0)


def test_one_brightness_factor_is_shared_by_every_frame_of_a_window():
    """Without noise, each window is scaled by one factor: the ratio is constant inside a window."""
    x = (windows() + 1) / 2 * 0.6 - 0.4          # stays below 1 after any factor <= 1.3: no clipping
    out = augment_windows(x, torch.Generator().manual_seed(3), max_noise_sigma=0.0)
    ratio = (out + 1) / (x + 1)
    for window in ratio:
        assert float(window.max() - window.min()) < 1e-4
    factors = ratio.flatten(1).mean(1)
    assert float(factors.min()) >= 0.7 - 1e-4 and float(factors.max()) <= 1.3 + 1e-4
    assert float(factors.std()) > 0.01             # different windows get different factors


def test_augmentation_is_reproducible_from_its_generator():
    x = windows()
    first = augment_windows(x, torch.Generator().manual_seed(7))
    second = augment_windows(x, torch.Generator().manual_seed(7))
    third = augment_windows(x, torch.Generator().manual_seed(8))
    torch.testing.assert_close(first, second, atol=0, rtol=0)
    assert not torch.equal(first, third)


@pytest.mark.parametrize("brightness, sigma", [((0.0, 1.0), 0.05), ((1.3, 0.7), 0.05), ((0.7, 1.3), -0.1)])
def test_invalid_augmentation_ranges_are_rejected(brightness, sigma):
    with pytest.raises(ValueError):
        augment_windows(windows(), torch.Generator(), brightness=brightness, max_noise_sigma=sigma)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_augmentation_returns_to_the_input_device():
    x = windows().cuda()
    assert augment_windows(x, torch.Generator().manual_seed(0)).device == x.device


# Bootstrap AUC helper ---------------------------------------------------------------------------
@pytest.mark.parametrize("seed", range(5))
def test_rank_auc_equals_sklearn_including_ties(seed):
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 2, 500)
    scores = np.round(rng.normal(labels * 0.7, 1.0), 1)      # rounding creates many ties
    assert fast_auc(labels, scores) == pytest.approx(roc_auc_score(labels, scores), abs=1e-12)


def test_rank_auc_is_undefined_for_one_class():
    assert np.isnan(fast_auc(np.zeros(10, dtype=int), np.arange(10.0)))


# Localisation judging ---------------------------------------------------------------------------
def test_a_box_centred_on_the_object_is_a_hit_with_its_iou():
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[20:40, 30:50] = 1
    result = localisation_eval.judge((30, 20, 50, 40), mask)
    assert result == {"has_gt": True, "hit": True, "iou": 1.0, "iou_hit": True}
    off = localisation_eval.judge((60, 60, 90, 90), mask)
    assert (off["hit"], off["iou"], off["iou_hit"]) == (False, 0.0, False)


def test_iou_is_taken_against_the_best_of_several_objects():
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[0:10, 0:10] = 1
    mask[50:70, 50:70] = 1
    assert localisation_eval.judge((50, 50, 70, 75), mask)["iou"] == pytest.approx(400 / 500)


def test_switching_dataset_rebinds_every_dataset_specific_setting():
    try:
        localisation_eval.use("avenue")
        assert (localisation_eval.DATASET, localisation_eval.FPS) == ("avenue", 25.0)
        assert "avenue" in str(localisation_eval.FRAMES) and "avenue" in localisation_eval.RUN
    finally:
        localisation_eval.use("ped2")
    assert (localisation_eval.DATASET, localisation_eval.FPS) == ("ped2", 15.0)


# Figure build -----------------------------------------------------------------------------------
def test_a_figure_whose_inputs_are_missing_is_skipped_not_fatal(monkeypatch, capsys):
    drawn = []

    def missing() -> None:
        raise FileNotFoundError(2, "No such file", "results/absent.csv")

    monkeypatch.setattr(make_analysis_figures, "FIGURES", {"absent": missing, "present": lambda: drawn.append(1)})
    make_analysis_figures.build_all()
    assert drawn == [1]
    assert "absent skipped" in capsys.readouterr().out
