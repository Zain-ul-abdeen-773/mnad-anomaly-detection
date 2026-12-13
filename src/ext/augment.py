"""E13: photometric training augmentation (brief Section 10.7).

Each training window gets one random brightness factor and one random noise
level, shared by all of its frames (a camera changes the whole clip, not one
frame). Inputs and target are perturbed alike. Off unless the configuration has
an ``augment`` mapping, so the baseline training is unchanged.
"""

from __future__ import annotations

import torch


def augment_windows(
    windows: torch.Tensor,
    generator: torch.Generator,
    brightness: tuple[float, float] = (0.7, 1.3),
    max_noise_sigma: float = 0.05,
) -> torch.Tensor:
    """``windows``: (B, C, H, W) in [-1, 1]. Returns a perturbed copy in [-1, 1]."""
    low, high = brightness
    if not 0 < low <= high or max_noise_sigma < 0:
        raise ValueError("Invalid augmentation range.")
    batch = windows.shape[0]
    factor = torch.empty(batch, 1, 1, 1).uniform_(low, high, generator=generator)
    sigma = torch.empty(batch, 1, 1, 1).uniform_(0.0, max_noise_sigma, generator=generator)
    noise = torch.randn(windows.shape, generator=generator)
    unit = (windows.float().cpu() + 1.0) / 2.0
    unit = (unit * factor + sigma * noise).clamp(0.0, 1.0)
    return (unit * 2.0 - 1.0).to(windows.device, windows.dtype)
