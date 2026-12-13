"""Full MNAD model for reconstruction and future-frame prediction.

Reference: Park, Noh and Ham, "Learning Memory-guided Normality for Anomaly
Detection", CVPR 2020 (https://github.com/cvlab-yonsei/MNAD). This module is an
independent re-implementation in modern PyTorch; see NOTES.md for deviations.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import torch
from torch import nn

from src.models.blocks import Decoder, Encoder
from src.models.memory import MemoryModule
from src.utils.io import load_checkpoint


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

    @classmethod
    def from_config(
        cls, config: Mapping[str, Any], distance: str | None = None
    ) -> "MNAD":
        """Build a model from an experiment/checkpoint config.

        This is the single place where config keys map to constructor
        arguments, so training, evaluation, calibration, streaming, export and
        benchmarking can never silently disagree about the architecture.
        ``distance`` optionally overrides the test-time feature distance (A7);
        it changes no weights.
        """
        return cls(
            variant=str(config["variant"]),
            num_items=int(config["num_items"]),
            fdim=int(config["fdim"]),
            tau=float(config.get("tau", 1.0)),
            use_memory=bool(config["use_memory"]),
            margin=float(config.get("margin", 1.0)),
            distance=distance or str(config.get("distance", "mse")),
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


def load_model(
    checkpoint_path: str | Path,
    device: torch.device,
    distance: str | None = None,
) -> tuple[MNAD, dict[str, Any]]:
    """Rebuild a model from a state-dict checkpoint and restore its memory.

    Returns the model in eval mode together with the raw checkpoint dict. The
    memory items are a registered buffer, so ``load_state_dict`` restores them;
    the explicit check guards against evaluating a memory model whose
    checkpoint lost its memory (hard rule 8 of the project brief).
    """
    checkpoint = load_checkpoint(checkpoint_path, device)
    config = checkpoint.get("config")
    if not isinstance(config, dict):
        raise ValueError(f"Checkpoint {checkpoint_path} has no model configuration.")
    model = MNAD.from_config(config, distance=distance).to(device)
    if model.use_memory and "memory.items" not in checkpoint["model"]:
        raise ValueError(f"Checkpoint {checkpoint_path} is missing memory.items.")
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, checkpoint
