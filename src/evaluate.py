"""Single evaluator for MNAD baselines and scoring ablations."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data.dataset import WindowDataset, list_frames, list_videos
from src.eval.metrics import macro_auc, per_video_auc, safe_auc
from src.eval.scores import (
    align_labels,
    psnr_from_mse,
    regular_score,
    video_anomaly_score,
)
from src.ext.local_score import local_psnr, topk_mean
from src.ext.persistence import smooth_ema, smooth_gaussian
from src.eval.scores import minmax
from src.models.mnad import MNAD, load_model
from src.utils.io import save_json


@torch.no_grad()
def run_video(
    model: MNAD,
    dataset: WindowDataset,
    device: torch.device,
    gamma: float,
    allow_memory_update: bool = True,
    score_mode: str = "global",
    patch: int = 32,
    stride: int = 16,
    topk_fraction: float = 0.10,
    sweep_patches: Sequence[int] = (),
    sweep_fractions: Sequence[float] = (),
    amp: bool = False,
) -> dict[str, np.ndarray | None]:
    """Score one video in order and optionally update memory after scoring.

    ``sweep_patches``/``sweep_fractions`` additionally record worst-patch PSNR
    and top-k distance for every listed setting in the same pass (keys
    ``local_psnr_p<patch>`` and ``topk_dist_f<frac>``), so the E1 sweep reuses
    this evaluator instead of a second implementation. Sweep patches use
    stride = patch // 2. ``amp`` runs the network under fp16 autocast (CUDA
    only); the memory maths itself always stays in fp32.
    """
    model.eval()
    use_amp = amp and device.type == "cuda"
    sweep: dict[str, list[float]] = {
        **{f"local_psnr_p{size}": [] for size in sweep_patches},
        **{f"topk_dist_f{fraction:g}": [] for fraction in sweep_fractions},
    }
    psnrs: list[float] = []
    distances: list[float] = []
    local_psnrs: list[float] = []
    topk_distances: list[float] = []
    data_loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    for window in data_loader:
        window = window.to(device, non_blocking=True)
        if model.variant == "pred":
            inputs, target = window[:, :12], window[:, 12:]
        else:
            inputs, target = window, window
        with torch.autocast(device_type=device.type, enabled=use_amp):
            output = model(inputs, update_memory=False)
        prediction = output["out"].float()
        mse = F.mse_loss((prediction + 1.0) / 2.0, (target + 1.0) / 2.0)
        psnrs.append(float(psnr_from_mse(float(mse))))
        if output["dist"] is not None:
            distances.append(float(output["dist"].item()))
            topk_distances.append(topk_mean(output["dist_map"], topk_fraction))
        if score_mode in {"local", "mixed"}:
            local_psnrs.append(local_psnr(prediction, target, patch, stride))
        for size in sweep_patches:
            sweep[f"local_psnr_p{size}"].append(
                local_psnr(prediction, target, size, max(1, size // 2))
            )
        if output["dist_map"] is not None:
            for fraction in sweep_fractions:
                sweep[f"topk_dist_f{fraction:g}"].append(
                    topk_mean(output["dist_map"], fraction)
                )
        if (
            allow_memory_update
            and model.use_memory
            and regular_score(prediction, target) <= gamma
        ):
            queries = output["qf"]
            if queries is None or model.memory is None:
                raise RuntimeError("Memory update requested without memory queries.")
            model.memory.commit(queries)
    return {
        "psnr": np.asarray(psnrs, dtype=np.float64),
        "dist": np.asarray(distances, dtype=np.float64) if distances else None,
        "local_psnr": np.asarray(local_psnrs, dtype=np.float64)
        if local_psnrs
        else None,
        "topk_dist": np.asarray(topk_distances, dtype=np.float64)
        if topk_distances
        else None,
        **{
            key: np.asarray(values, dtype=np.float64)
            for key, values in sweep.items()
            if values
        },
    }


def _score_video(
    raw: dict[str, np.ndarray | None], score_mode: str, score_lambda: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    psnr = raw["psnr"]
    dist = raw["dist"]
    assert isinstance(psnr, np.ndarray)
    assert dist is None or isinstance(dist, np.ndarray)
    global_score = video_anomaly_score(psnr, dist, score_lambda)
    if score_mode == "global":
        return global_score, 1.0 - minmax(psnr), minmax(dist) if dist is not None else None

    local_psnr_values = raw["local_psnr"]
    topk_values = raw["topk_dist"]
    if local_psnr_values is None:
        raise ValueError("Local scoring arrays were not collected.")
    local_dist = topk_values if dist is not None else None
    local_score = video_anomaly_score(local_psnr_values, local_dist, score_lambda)
    if score_mode == "local":
        return (
            local_score,
            1.0 - minmax(local_psnr_values),
            minmax(local_dist) if local_dist is not None else None,
        )
    return (
        0.5 * (global_score + local_score),
        0.5 * (1.0 - minmax(psnr) + 1.0 - minmax(local_psnr_values)),
        _average_optional(
            minmax(dist) if dist is not None else None,
            minmax(local_dist) if local_dist is not None else None,
        ),
    )


def _average_optional(
    first: np.ndarray | None, second: np.ndarray | None
) -> np.ndarray | None:
    if first is None:
        return second
    if second is None:
        return first
    return 0.5 * (first + second)


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    dataset_root: str | Path,
    labels_path: str | Path,
    output_dir: str | Path | None = None,
    allow_memory_update: bool = True,
    reset_per_video: bool = False,
    score_mode: str = "global",
    patch: int = 32,
    stride: int = 16,
    topk_fraction: float = 0.10,
    smoothing: str = "none",
    smoothing_sigma: float = 2.0,
    smoothing_alpha: float = 0.3,
    distance: str | None = None,
    sweep_patches: Sequence[int] = (),
    sweep_fractions: Sequence[float] = (),
    amp: bool = False,
    gamma: float | None = None,
) -> dict[str, Any]:
    """Evaluate one checkpoint and persist metrics and per-frame score arrays.

    ``gamma`` overrides the configured test-time update gate (ablation A5): the
    memory is updated after a frame whose regular score is at most ``gamma``;
    ``float("inf")`` updates after every frame, a negative value never updates.
    """
    if score_mode not in {"global", "local", "mixed"}:
        raise ValueError("score_mode must be global, local or mixed.")
    if smoothing not in {"none", "gaussian", "ema"}:
        raise ValueError("smoothing must be none, gaussian or ema.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_model(checkpoint_path, device, distance=distance)
    config = checkpoint["config"]

    test_dir = Path(dataset_root) / config["dataset"] / "testing" / "frames"
    names = list_videos(test_dir)
    if not names:
        raise ValueError(f"No test videos found under {test_dir}.")
    lengths = [len(list_frames(test_dir / name)) for name in names]
    labels = np.load(labels_path, allow_pickle=False).reshape(-1)
    aligned_labels = align_labels(labels, lengths, int(config["t_length"]) - 1)
    per_video: dict[str, dict[str, np.ndarray | None]] = {}
    score_by_video: dict[str, np.ndarray] = {}
    psnr_score_by_video: dict[str, np.ndarray] = {}
    dist_score_by_video: dict[str, np.ndarray] = {}
    labels_by_video: dict[str, np.ndarray] = {}
    offset = int(config["t_length"]) - 1
    label_start = 0
    initial_memory = (
        model.memory.items.clone()
        if model.use_memory and model.memory is not None
        else None
    )
    total_seconds = 0.0
    update_gate = float(config.get("gamma", 0.01)) if gamma is None else float(gamma)

    for name, length in zip(names, lengths):
        if reset_per_video and initial_memory is not None:
            model.memory.items.copy_(initial_memory)
        dataset = WindowDataset(
            test_dir,
            int(config["t_length"]),
            int(config["img_size"]),
            videos=[name],
        )
        started = time.perf_counter()
        raw = run_video(
            model,
            dataset,
            device,
            update_gate,
            allow_memory_update,
            score_mode,
            patch,
            stride,
            topk_fraction,
            sweep_patches,
            sweep_fractions,
            amp,
        )
        total_seconds += time.perf_counter() - started
        score, psnr_only, dist_only = _score_video(
            raw, score_mode, float(config.get("score_lambda", 0.6))
        )
        if smoothing == "gaussian":
            score = smooth_gaussian(score, smoothing_sigma)
        elif smoothing == "ema":
            score = smooth_ema(score, smoothing_alpha)
        per_video[name] = {**raw, "score": score}
        score_by_video[name] = score
        psnr_score_by_video[name] = psnr_only
        if dist_only is not None:
            dist_score_by_video[name] = dist_only
        labels_by_video[name] = labels[label_start + offset : label_start + length]
        label_start += length

    all_scores = np.concatenate(list(score_by_video.values()))
    all_psnr_scores = np.concatenate(list(psnr_score_by_video.values()))
    all_dist_scores = (
        np.concatenate(list(dist_score_by_video.values()))
        if dist_score_by_video
        else None
    )
    if len(aligned_labels) != len(all_scores):
        raise ValueError(
            f"Score/label length mismatch: {len(all_scores)} != {len(aligned_labels)}"
        )
    video_aucs = per_video_auc(labels_by_video, score_by_video)
    metrics: dict[str, Any] = {
        "auc": safe_auc(aligned_labels, all_scores),
        "auc_psnr_only": safe_auc(aligned_labels, all_psnr_scores),
        "auc_dist_only": safe_auc(aligned_labels, all_dist_scores)
        if all_dist_scores is not None
        else None,
        "macro_auc": macro_auc(video_aucs),
        "per_video_auc": video_aucs,
        "scored_frames": len(all_scores),
        "video_count": len(names),
        "checkpoint": str(Path(checkpoint_path)),
        "variant": config["variant"],
        "dataset": config["dataset"],
        "use_memory": bool(config["use_memory"]),
        "seed": int(config["seed"]),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "configured_epochs": config.get("epochs"),
        "score_mode": score_mode,
        "smoothing": smoothing,
        "smoothing_sigma": smoothing_sigma if smoothing == "gaussian" else None,
        "smoothing_alpha": smoothing_alpha if smoothing == "ema" else None,
        "memory_update": allow_memory_update,
        "gamma": update_gate if np.isfinite(update_gate) else "inf",
        "reset_per_video": reset_per_video,
        "distance": model.memory.distance if model.memory is not None else None,
        "amp": bool(amp and device.type == "cuda"),
        "seconds_per_frame": total_seconds / len(all_scores),
        "fps": len(all_scores) / total_seconds if total_seconds > 0 else None,
    }
    destination = (
        Path(output_dir)
        if output_dir is not None
        else Path("results") / Path(checkpoint_path).parent.name
    )
    destination.mkdir(parents=True, exist_ok=True)
    save_json(destination / "metrics.json", metrics)
    arrays: dict[str, np.ndarray] = {
        "labels": aligned_labels,
        "scores": all_scores,
        "psnr_score": all_psnr_scores,
    }
    if all_dist_scores is not None:
        arrays["distance_score"] = all_dist_scores
    for name, values in per_video.items():
        for key, value in values.items():
            if isinstance(value, np.ndarray):
                arrays[f"{name}__{key}"] = value
    np.savez_compressed(destination / "scores.npz", **arrays)
    return metrics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset-root", default="dataset")
    parser.add_argument("--labels", required=True)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--no-memory-update", action="store_true")
    parser.add_argument("--reset-per-video", action="store_true")
    parser.add_argument("--score-mode", choices=("global", "local", "mixed"), default="global")
    parser.add_argument("--patch", type=int, default=32)
    parser.add_argument("--stride", type=int, default=16)
    parser.add_argument("--topk-fraction", type=float, default=0.10)
    parser.add_argument(
        "--smoothing", choices=("none", "gaussian", "ema"), default="none"
    )
    parser.add_argument("--smoothing-sigma", type=float, default=2.0)
    parser.add_argument("--smoothing-alpha", type=float, default=0.3)
    parser.add_argument(
        "--distance",
        choices=("mse", "l2"),
        default=None,
        help="Override the test-time feature distance D_t (ablation A7).",
    )
    parser.add_argument(
        "--sweep-patches", default="", help="E1 sweep, e.g. 16,32,64 (stride = patch/2)."
    )
    parser.add_argument(
        "--sweep-fractions", default="", help="E1 sweep, e.g. 1.0,0.5,0.25,0.1,0.05."
    )
    parser.add_argument(
        "--amp", action="store_true", help="fp16 autocast inference (CUDA only)."
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=None,
        help="Override the test-time update gate (A5); 'inf' updates after every frame.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    metrics = evaluate_checkpoint(
        args.checkpoint,
        args.dataset_root,
        args.labels,
        args.output_dir,
        not args.no_memory_update,
        args.reset_per_video,
        args.score_mode,
        args.patch,
        args.stride,
        args.topk_fraction,
        args.smoothing,
        args.smoothing_sigma,
        args.smoothing_alpha,
        args.distance,
        [int(value) for value in args.sweep_patches.split(",") if value],
        [float(value) for value in args.sweep_fractions.split(",") if value],
        args.amp,
        args.gamma,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
