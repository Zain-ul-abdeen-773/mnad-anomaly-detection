"""E1 spatial scoring: worst-patch PSNR and top-k feature distance."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def local_psnr(
    output: torch.Tensor,
    target: torch.Tensor,
    patch: int = 32,
    stride: int = 16,
) -> float:
    """Return PSNR of the highest-error spatial patch."""
    if patch <= 0 or stride <= 0:
        raise ValueError("patch and stride must be positive.")
    error = (((output + 1) / 2) - ((target + 1) / 2)).pow(2).mean(
        dim=1, keepdim=True
    )
    if patch > min(error.shape[-2:]):
        raise ValueError("patch cannot exceed the frame dimensions.")
    patch_mse = F.avg_pool2d(error, kernel_size=patch, stride=stride)
    return float(10.0 * torch.log10(1.0 / (patch_mse.max() + 1e-10)))


def topk_mean(dist_map: torch.Tensor, frac: float = 0.10) -> float:
    """Average the largest fraction of positions in a feature-distance map."""
    if not 0.0 < frac <= 1.0:
        raise ValueError("frac must be in (0,1].")
    values = dist_map.flatten()
    count = max(1, round(frac * values.numel()))
    return float(values.topk(count).values.mean())
