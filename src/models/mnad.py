"""Full MNAD model for reconstruction and future-frame prediction."""

from __future__ import annotations

import torch
from torch import nn

from src.models.blocks import Decoder, Encoder
from src.models.memory import MemoryModule


class MNAD(nn.Module):
    """Memory-guided normality model with an optional memory ablation."""

    def __init__(
        self,
        variant: str = "pred",
        num_items: int = 10,
        fdim: int = 512,
        tau: float = 1.0,
        use_memory: bool = True,
        margin: float = 1.0,
        distance: str = "mse",
    ) -> None:
        super().__init__()
        if variant not in {"pred", "recon"}:
            raise ValueError("variant must be 'pred' or 'recon'.")
        self.variant = variant
        self.use_memory = use_memory
        self.encoder = Encoder(12 if variant == "pred" else 3, fdim)
        self.memory = (
            MemoryModule(num_items, fdim, margin, tau, distance)
            if use_memory
            else None
        )
        self.decoder = Decoder(
            2 * fdim if use_memory else fdim,
            out_channels=3,
            use_skip=variant == "pred",
        )

    def forward(
        self, x: torch.Tensor, update_memory: bool | None = None
    ) -> dict[str, torch.Tensor | None]:
        if update_memory is None:
            update_memory = self.training
        features, skips = self.encoder(x)
        selected_skips = skips if self.variant == "pred" else None
        if self.use_memory:
            result = self.memory(features, update=update_memory)
            result["out"] = self.decoder(result["z"], selected_skips)
            return result
        zero = features.new_zeros(())
        return {
            "out": self.decoder(features, selected_skips),
            "compact": zero,
            "separate": zero,
            "dist": None,
            "dist_map": None,
            "qf": None,
        }
