"""Frame/video scoring primitives for MNAD."""

from __future__ import annotations

import numpy as np
import torch


def psnr_from_mse(mse: float | np.ndarray, eps: float = 1e-10) -> float | np.ndarray:
    """PSNR for inputs in [0,1] with peak value one."""
    return 10.0 * np.log10(1.0 / (np.asarray(mse, dtype=np.float64) + eps))


def minmax(values: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Min-max normalize a single video, guarding constant inputs."""
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        raise ValueError("Cannot normalize an empty score sequence.")
    minimum = values.min()
    return (values - minimum) / (values.max() - minimum + eps)


def video_anomaly_score(
    psnr: np.ndarray,
    dist: np.ndarray | None,
    lam: float,
) -> np.ndarray:
    """Combine per-video normalized quality and memory-distance signals."""
    if not 0.0 <= lam <= 1.0:
        raise ValueError("lam must be in [0,1].")
    psnr_score = 1.0 - minmax(psnr)
    if dist is None:
        return psnr_score
    if len(psnr) != len(dist):
        raise ValueError("PSNR and feature-distance arrays must have equal length.")
    return lam * psnr_score + (1.0 - lam) * minmax(dist)


def regular_score(output: torch.Tensor, target: torch.Tensor) -> float:
    """Weighted pixel error used only to gate test-time memory updates."""
    error = (((output + 1.0) / 2.0) - ((target + 1.0) / 2.0)).pow(2)
    weights = 1.0 - torch.exp(-error)
    return float((weights * error).sum() / weights.sum().clamp_min(1e-12))


def align_labels(
    labels: np.ndarray, lengths: list[int], offset: int
) -> np.ndarray:
    """Drop the unscored initial frames independently from every video."""
    flattened = np.asarray(labels).reshape(-1)
    if offset < 0:
        raise ValueError("offset must be non-negative.")
    if int(sum(lengths)) != len(flattened):
        raise ValueError(
            f"Label count ({len(flattened)}) does not match video frames "
            f"({sum(lengths)})."
        )
    if any(length < offset for length in lengths):
        raise ValueError("A video is shorter than the prediction label offset.")
    aligned = []
    start = 0
    for length in lengths:
        aligned.append(flattened[start + offset : start + length])
        start += length
    return np.concatenate(aligned) if aligned else np.empty(0, dtype=flattened.dtype)
