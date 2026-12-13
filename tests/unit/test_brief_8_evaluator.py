"""Brief Section 8: evaluator pitfalls (8.4) and cross-checks (8.5).

The cross-checks run through the real evaluator (``evaluate_checkpoint`` and
``run_video``) on small synthetic videos written to a temporary folder:

* oracle: a stand-in model whose prediction error is large exactly on the
  abnormal frames must give AUC 1.0;
* shuffle: shuffling the labels must give AUC near 0.5;
* random weights: an untrained MNAD on frames whose labels are unrelated to
  their content must score near 0.5.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from torch import nn

import src.evaluate as evaluate_module
from src.data.dataset import WindowDataset
from src.eval.metrics import macro_auc, per_video_auc, safe_auc
from src.eval.scores import align_labels, video_anomaly_score
from src.evaluate import _score_video, evaluate_checkpoint, run_video
from src.models.mnad import MNAD

DEVICE = torch.device("cpu")


def write_videos(root: Path, split: str, frames: dict[str, list[int]], size: int = 32) -> Path:
    """Write uniform grey frames; ``frames[name]`` lists the grey level of each frame."""
    for name, levels in frames.items():
        folder = root / "ped2" / split / "frames" / name
        folder.mkdir(parents=True, exist_ok=True)
        for index, level in enumerate(levels):
            image = np.full((size, size, 3), level, dtype=np.uint8)
            assert cv2.imwrite(str(folder / f"{index:04d}.png"), image)
    return root / "ped2" / split / "frames"


class StubModel(nn.Module):
    """Evaluator-compatible stand-in: predicts a fixed frame, optional fake memory."""

    def __init__(self, variant: str = "pred", constant: float = -1.0) -> None:
        super().__init__()
        self.variant = variant
        self.use_memory = False
        self.memory = None
        self.constant = constant

    def forward(self, x: torch.Tensor, update_memory: bool | None = None) -> dict:
        out = torch.full((x.shape[0], 3, *x.shape[-2:]), self.constant, device=x.device)
        return {"out": out, "dist": None, "dist_map": None, "qf": None}


# 8.5 oracle -------------------------------------------------------------------------------
def test_oracle_model_through_the_full_evaluator_gives_auc_one(tmp_path, monkeypatch):
    # Abnormal frames are bright; the stub predicts black, so its error (low PSNR)
    # is largest exactly on the abnormal frames.
    levels = {"01": [20] * 6 + [240] * 4 + [20] * 4, "02": [20] * 8 + [240] * 6, "03": [240] * 3 + [20] * 6 + [240] * 3}
    write_videos(tmp_path, "testing", levels)
    labels = np.concatenate([(np.array(v) > 128).astype(np.uint8) for v in levels.values()])
    label_path = tmp_path / "labels.npy"
    np.save(label_path, labels.reshape(1, -1))          # pitfall 3: official arrays are (1, N)

    config = {"dataset": "ped2", "variant": "pred", "use_memory": False, "t_length": 5,
              "img_size": 32, "seed": 2020, "score_lambda": 0.6, "gamma": 0.01, "epochs": 2}
    monkeypatch.setattr(evaluate_module, "load_model",
                        lambda *a, **k: (StubModel(), {"config": config, "epoch": 2}))
    metrics = evaluate_checkpoint(tmp_path / "ckpt" / "last.pt", tmp_path, label_path,
                                  output_dir=tmp_path / "out")
    assert metrics["auc"] == 1.0
    assert metrics["scored_frames"] == len(labels) - 4 * len(levels)   # pitfall 2, per video
    assert (tmp_path / "out" / "metrics.json").is_file()
    archive = np.load(tmp_path / "out" / "scores.npz")
    assert len(archive["scores"]) == metrics["scored_frames"]
    np.testing.assert_array_equal(archive["labels"], align_labels(labels, [14, 14, 12], 4))


def test_oracle_built_directly_from_labels_gives_auc_one():
    rng = np.random.default_rng(0)
    labels_by_video = {f"{i:02d}": (rng.random(200) < 0.3).astype(int) for i in range(6)}
    scores = {}
    for name, labels in labels_by_video.items():
        psnr = np.where(labels == 1, 25.0, 35.0) + rng.normal(0, 0.1, labels.size)
        scores[name] = video_anomaly_score(psnr, None, 1.0)
    y = np.concatenate(list(labels_by_video.values()))
    assert safe_auc(y, np.concatenate(list(scores.values()))) == pytest.approx(1.0)


# 8.5 shuffle ------------------------------------------------------------------------------
def test_shuffled_labels_give_auc_near_one_half():
    rng = np.random.default_rng(1)
    labels = (rng.random(20000) < 0.4).astype(int)
    scores = labels + rng.normal(0, 0.1, labels.size)     # a near-perfect detector
    assert safe_auc(labels, scores) > 0.99
    shuffled = rng.permutation(labels)
    assert abs(safe_auc(shuffled, scores) - 0.5) < 0.02


# 8.5 random weights -----------------------------------------------------------------------
@pytest.mark.slow
def test_random_weights_model_scores_near_chance(tmp_path):
    rng = np.random.default_rng(2)
    names = [f"{i:02d}" for i in range(1, 5)]
    for name in names:                                   # random-noise frames
        folder = tmp_path / "ped2" / "testing" / "frames" / name
        folder.mkdir(parents=True)
        for index in range(30):
            assert cv2.imwrite(str(folder / f"{index:04d}.png"),
                               rng.integers(0, 256, (32, 32, 3), dtype=np.uint8))
    labels = (rng.random(30 * len(names)) < 0.4).astype(np.uint8)  # unrelated to content
    for start in range(0, labels.size, 30):              # every video has both classes
        labels[start + 5], labels[start + 6] = 0, 1
    np.save(tmp_path / "labels.npy", labels)
    torch.manual_seed(2020)
    config = {"dataset": "ped2", "variant": "pred", "use_memory": True, "num_items": 4, "fdim": 16,
              "tau": 1.0, "t_length": 5, "img_size": 32, "seed": 2020, "score_lambda": 0.6,
              "gamma": 0.01, "epochs": 0}
    model = MNAD.from_config(config)
    torch.save({"model": model.state_dict(), "config": config, "epoch": 0}, tmp_path / "rand.pt")
    metrics = evaluate_checkpoint(tmp_path / "rand.pt", tmp_path, tmp_path / "labels.npy",
                                  output_dir=tmp_path / "out")
    assert 0.25 < metrics["auc"] < 0.75


# 8.4 pitfalls ------------------------------------------------------------------------------
def test_pitfall_1_scores_are_normalised_per_video_not_globally():
    # Video A has high PSNR overall, video B low; within each, abnormal frames have lower PSNR.
    psnr = {"A": np.array([40.0, 40.0, 38.0]), "B": np.array([30.0, 30.0, 28.0])}
    labels = np.array([0, 0, 1, 0, 0, 1])
    per_video = np.concatenate([_score_video({"psnr": v, "dist": None}, "global", 0.6)[0]
                                for v in psnr.values()])
    assert safe_auc(labels, per_video) == 1.0
    global_minmax = 1 - np.concatenate(list(psnr.values()))
    assert safe_auc(labels, global_minmax) < 1.0      # what a global normalisation would give


def test_pitfall_1_score_is_invariant_to_an_affine_change_of_one_video():
    rng = np.random.default_rng(3)
    psnr, dist = rng.normal(30, 2, 50), rng.random(50)
    base = video_anomaly_score(psnr, dist, 0.6)
    np.testing.assert_allclose(video_anomaly_score(3 * psnr + 7, 0.5 * dist + 2, 0.6), base, atol=1e-7)


def test_pitfall_2_label_offset_is_dropped_from_every_video():
    labels = np.arange(6 + 7 + 8)
    aligned = align_labels(labels, [6, 7, 8], offset=4)
    np.testing.assert_array_equal(aligned, [4, 5, 10, 11, 12, 17, 18, 19, 20])


def test_pitfall_4_high_score_means_abnormal():
    psnr = np.array([35.0, 34.0, 20.0, 35.0])            # frame 2 badly predicted
    dist = np.array([0.1, 0.1, 0.9, 0.1])                # and far from memory
    score = video_anomaly_score(psnr, dist, 0.6)
    assert score.argmax() == 2
    assert safe_auc(np.array([0, 0, 1, 0]), score) == 1.0


def test_pitfall_5_psnr_is_computed_on_zero_one_images(tmp_path):
    split = write_videos(tmp_path, "testing", {"01": [128] * 6})
    dataset = WindowDataset(split, 5, 32, videos=["01"])
    target_value = float(dataset[0][12:].mean())          # grey level in [-1, 1]
    # predict target + 0.2 on the [-1, 1] scale = an error of 0.1 on the [0, 1] scale
    stub = StubModel(constant=target_value + 0.2)
    raw = run_video(stub, dataset, DEVICE, gamma=0.01)
    assert raw["psnr"] == pytest.approx(np.full(2, 20.0), abs=0.05)   # 10*log10(1/0.01)


def test_pitfall_6_evaluation_runs_in_eval_mode_and_leaves_batchnorm_statistics(tmp_path):
    split = write_videos(tmp_path, "testing", {"01": list(range(10, 90, 10))})
    dataset = WindowDataset(split, 5, 32, videos=["01"])
    model = MNAD(variant="pred", use_memory=True, num_items=4, fdim=16).train()
    stats = {k: v.clone() for k, v in model.state_dict().items() if "running" in k}
    assert stats, "the model is expected to contain batch-norm layers"
    run_video(model, dataset, DEVICE, gamma=-1.0)
    assert not model.training
    for key, value in stats.items():
        torch.testing.assert_close(model.state_dict()[key], value, atol=0, rtol=0)


@pytest.mark.parametrize("gamma,allow,should_change", [(-1.0, True, False), (1e9, True, True),
                                                         (1e9, False, False)])
def test_pitfall_7_memory_updates_only_when_regular_score_at_most_gamma(tmp_path, gamma, allow, should_change):
    split = write_videos(tmp_path, "testing", {"01": list(range(10, 110, 10))})
    dataset = WindowDataset(split, 5, 32, videos=["01"])
    torch.manual_seed(4)
    model = MNAD(variant="pred", use_memory=True, num_items=4, fdim=16)
    before = model.memory.items.clone()
    run_video(model, dataset, DEVICE, gamma=gamma, allow_memory_update=allow)
    changed = bool((model.memory.items - before).abs().max() > 0)
    assert changed is should_change


def test_pitfall_7_a_frame_is_scored_before_the_memory_update_it_triggers(tmp_path):
    split = write_videos(tmp_path, "testing", {"01": list(range(10, 110, 10))})
    dataset = WindowDataset(split, 5, 32, videos=["01"])
    torch.manual_seed(5)
    model = MNAD(variant="pred", use_memory=True, num_items=4, fdim=16)
    initial = model.memory.items.clone()
    frozen = run_video(model, dataset, DEVICE, gamma=-1.0)["dist"]
    model.memory.items.copy_(initial)
    updating = run_video(model, dataset, DEVICE, gamma=1e9)["dist"]
    assert frozen[0] == pytest.approx(updating[0], abs=0)      # same memory for frame 0
    assert not np.allclose(frozen[1:], updating[1:])          # later frames see the update


def test_pitfall_10_constant_video_gives_finite_scores():
    # min-max of a constant series is 0, so the PSNR term (1 - g) is 1 on every frame:
    # finite, and a constant video adds no ordering information of its own.
    score = video_anomaly_score(np.full(9, 31.0), np.full(9, 0.2), 0.6)
    assert np.isfinite(score).all()
    assert np.ptp(score) == 0


def test_macro_auc_ignores_single_class_videos():
    labels = {"01": np.array([0, 1, 0, 1]), "08": np.array([1, 1, 1, 1])}
    scores = {"01": np.array([0.1, 0.9, 0.2, 0.8]), "08": np.array([0.3, 0.2, 0.1, 0.4])}
    per_video = per_video_auc(labels, scores)
    assert per_video["08"] is None
    assert macro_auc(per_video) == 1.0


def test_gamma_override_reaches_the_update_gate_and_is_recorded(tmp_path):
    """A5 sweeps gamma from the command line; the override must replace the configured value."""
    rng = np.random.default_rng(6)
    for name in ("01", "02"):
        folder = tmp_path / "ped2" / "testing" / "frames" / name
        folder.mkdir(parents=True)
        for index in range(12):
            assert cv2.imwrite(str(folder / f"{index:04d}.png"), rng.integers(0, 256, (32, 32, 3), dtype=np.uint8))
    labels = np.zeros(24, dtype=np.uint8)
    labels[[6, 7, 18, 19]] = 1
    np.save(tmp_path / "labels.npy", labels)
    torch.manual_seed(7)
    config = {"dataset": "ped2", "variant": "pred", "use_memory": True, "num_items": 4, "fdim": 16, "tau": 1.0,
              "t_length": 5, "img_size": 32, "seed": 2020, "score_lambda": 0.6, "gamma": 0.01, "epochs": 0}
    torch.save({"model": MNAD.from_config(config).state_dict(), "config": config, "epoch": 0}, tmp_path / "m.pt")
    results = {}
    for gamma in (-1.0, float("inf"), None):
        results[gamma] = evaluate_checkpoint(tmp_path / "m.pt", tmp_path, tmp_path / "labels.npy",
                                             output_dir=tmp_path / f"out_{gamma}", gamma=gamma)
    assert results[-1.0]["gamma"] == -1.0
    assert results[float("inf")]["gamma"] == "inf"
    assert results[None]["gamma"] == 0.01
    frozen = np.load(tmp_path / "out_-1.0" / "scores.npz")["02__dist"]
    always = np.load(tmp_path / "out_inf" / "scores.npz")["02__dist"]
    assert not np.allclose(frozen, always)        # the second video sees an updated memory
