"""Fit normal-only score bounds for causal video scoring.

Calibration data must be normal training footage; never point this script at
the benchmark test split.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.data.dataset import WindowDataset, list_videos
from src.evaluate import run_video
from src.ext.local_score import local_psnr, topk_mean
from src.ext.persistence import smooth_ema
from src.models.mnad import MNAD
from src.utils.io import load_checkpoint

PERCENTILES = (90.0, 95.0, 99.0, 99.5, 99.9, 99.99)


def _bounds(values: np.ndarray) -> tuple[float, float]:
    lower, upper = np.percentile(values, [1.0, 99.0])
    if upper <= lower:
        upper = lower + 1e-8
    return float(lower), float(upper)


def _scale(values: np.ndarray, lower: float, upper: float) -> np.ndarray:
    return np.clip((values - lower) / (upper - lower), 0.0, 1.0)


def calibrate(
    checkpoint_path: str | Path,
    dataset_root: str | Path,
    videos: list[str] | None = None,
    output_path: str | Path = "results/calibration.json",
    score_percentiles: tuple[float, ...] = PERCENTILES,
) -> dict[str, Any]:
    """Derive global/local score bounds from explicitly selected training videos."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = load_checkpoint(checkpoint_path, device)
    config = checkpoint["config"]
    training_dir = (
        Path(dataset_root) / config["dataset"] / "training" / "frames"
    )
    available = list_videos(training_dir)
    selected = videos or available[:2]
    if not selected:
        raise ValueError("No normal calibration videos were selected.")
    unknown = set(selected) - set(available)
    if unknown:
        raise ValueError(f"Unknown training videos: {', '.join(sorted(unknown))}")
    model = MNAD(
        variant=config["variant"],
        num_items=int(config["num_items"]),
        fdim=int(config["fdim"]),
        tau=float(config.get("tau", 1.0)),
        use_memory=bool(config["use_memory"]),
        margin=float(config.get("margin", 1.0)),
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    psnr_by_video = []
    distance_by_video = []
    local_psnr_by_video = []
    local_distance_by_video = []
    for video in selected:
        dataset = WindowDataset(
            training_dir,
            int(config["t_length"]),
            int(config["img_size"]),
            videos=[video],
        )
        raw = run_video(
            model,
            dataset,
            device,
            float(config.get("gamma", 0.01)),
            allow_memory_update=False,
            score_mode="local",
        )
        psnr_by_video.append(raw["psnr"])
        local_psnr_by_video.append(raw["local_psnr"])
        if raw["dist"] is not None:
            distance_by_video.append(raw["dist"])
            local_distance_by_video.append(raw["topk_dist"])
    psnr = np.concatenate(psnr_by_video).astype(np.float64)
    local_psnr_array = np.concatenate(local_psnr_by_video).astype(np.float64)
    psnr_low, psnr_high = _bounds(psnr)
    local_psnr_low, local_psnr_high = _bounds(local_psnr_array)
    lam = float(config.get("score_lambda", 0.6))
    payload: dict[str, Any] = {
        "source_split": "training",
        "source_videos": selected,
        "checkpoint": str(checkpoint_path),
        "score_lambda": lam,
        "psnr_low": psnr_low,
        "psnr_high": psnr_high,
    }
    if distance_by_video:
        distance = np.concatenate(distance_by_video).astype(np.float64)
        distance_low, distance_high = _bounds(distance)
        normal_scores = []
        for video_psnr, video_distance in zip(psnr_by_video, distance_by_video):
            normal_scores.append(
                smooth_ema(
                    lam * (1.0 - _scale(video_psnr, psnr_low, psnr_high))
                    + (1.0 - lam)
                    * _scale(video_distance, distance_low, distance_high)
                )
            )
        scores = np.concatenate(normal_scores)
        payload.update(
            {"distance_low": distance_low, "distance_high": distance_high}
        )
    else:
        distance_low, distance_high = 0.0, 1.0
        scores = np.concatenate(
            [
                smooth_ema(1.0 - _scale(video_psnr, psnr_low, psnr_high))
                for video_psnr in psnr_by_video
            ]
        )
        payload.update({"distance_low": distance_low, "distance_high": distance_high})
    payload["score_percentiles"] = {
        str(value): float(np.percentile(scores, value)) for value in score_percentiles
    }
    payload["threshold"] = payload["score_percentiles"].get("99.5")

    local_values: dict[str, Any] = {
        "psnr_low": local_psnr_low,
        "psnr_high": local_psnr_high,
        "topk_fraction": 0.10,
    }
    if local_distance_by_video:
        local_distance = np.concatenate(local_distance_by_video).astype(np.float64)
        local_distance_low, local_distance_high = _bounds(local_distance)
        local_normal_scores = []
        for video_psnr, video_distance in zip(
            local_psnr_by_video, local_distance_by_video
        ):
            local_normal_scores.append(
                smooth_ema(
                    lam
                    * (1.0 - _scale(video_psnr, local_psnr_low, local_psnr_high))
                    + (1.0 - lam)
                    * _scale(
                        video_distance, local_distance_low, local_distance_high
                    )
                )
            )
        local_scores = np.concatenate(local_normal_scores)
        local_values.update(
            {
                "distance_low": local_distance_low,
                "distance_high": local_distance_high,
            }
        )
    else:
        local_values.update({"distance_low": 0.0, "distance_high": 1.0})
        local_scores = np.concatenate(
            [
                smooth_ema(
                    1.0 - _scale(video_psnr, local_psnr_low, local_psnr_high)
                )
                for video_psnr in local_psnr_by_video
            ]
        )
    local_values["score_percentiles"] = {
        str(value): float(np.percentile(local_scores, value))
        for value in score_percentiles
    }
    local_values["threshold"] = local_values["score_percentiles"].get("99.5")
    payload["local_calibration"] = local_values
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset-root", default="dataset")
    parser.add_argument("--videos", default="", help="Comma-separated training video folder names.")
    parser.add_argument("--output", default="results/calibration.json")
    args = parser.parse_args()
    videos = [value.strip() for value in args.videos.split(",") if value.strip()]
    result = calibrate(
        args.checkpoint,
        args.dataset_root,
        videos or None,
        args.output,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
