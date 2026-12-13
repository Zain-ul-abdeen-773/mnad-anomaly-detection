"""Non-parametric memory read, loss and update operations for MNAD."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class MemoryModule(nn.Module):
    """A normalized memory bank stored as a state-dict buffer.

    The memory is intentionally not an optimizer parameter. It moves only via
    the explicit, no-gradient update rule.
    """

    def __init__(
        self,
        num_items: int = 10,
        dim: int = 512,
        margin: float = 1.0,
        temperature: float = 1.0,
        distance: str = "mse",
    ) -> None:
        super().__init__()
        if num_items < 2:
            raise ValueError("At least two memory items are required for triplet loss.")
        if temperature <= 0:
            raise ValueError("Memory read temperature must be positive.")
        if distance not in {"mse", "l2"}:
            raise ValueError("distance must be 'mse' or 'l2'.")
        self.num_items = num_items
        self.dim = dim
        self.margin = margin
        self.temperature = temperature
        self.distance = distance
        self.register_buffer("items", F.normalize(torch.rand(num_items, dim), dim=1))

    @staticmethod
    def flatten(features: torch.Tensor) -> torch.Tensor:
        """Convert (B,D,H,W) features into L2-normalized (B*H*W,D) queries."""
        normalized = F.normalize(features, dim=1)
        return normalized.permute(0, 2, 3, 1).reshape(-1, features.shape[1])

    def losses(
        self, queries: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        similarities = queries @ self.items.t()
        nearest = similarities.topk(2, dim=1).indices
        positive = self.items[nearest[:, 0]]
        negative = self.items[nearest[:, 1]]
        squared_distance = (queries - positive).pow(2).mean(dim=1)
        compactness = squared_distance.mean()
        separateness = F.triplet_margin_loss(
            queries, positive, negative, margin=self.margin
        )
        feature_distance = (
            torch.linalg.vector_norm(queries - positive, ord=2, dim=1)
            if self.distance == "l2"
            else squared_distance
        )
        return compactness, separateness, feature_distance

    @torch.no_grad()
    def updated_items(self, queries: torch.Tensor) -> torch.Tensor:
        """Return one MNAD soft-assignment update without mutating the buffer."""
        queries = queries.detach().float()
        similarities = queries @ self.items.t()
        weights = F.softmax(similarities, dim=0)
        weights = weights / weights.max(dim=0, keepdim=True).values.clamp_min(1e-12)
        assignments = F.one_hot(
            similarities.argmax(dim=1), num_classes=self.num_items
        ).to(dtype=queries.dtype)
        deltas = (weights * assignments).t() @ queries
        return F.normalize(self.items + deltas, dim=1)

    @torch.no_grad()
    def commit(self, queries: torch.Tensor) -> None:
        """Apply the memory update in place."""
        self.items.copy_(self.updated_items(queries))

    def read(self, queries: torch.Tensor) -> torch.Tensor:
        weights = F.softmax(
            (queries @ self.items.t()).detach() / self.temperature, dim=1
        )
        return weights @ self.items

    def forward(self, features: torch.Tensor, update: bool = False) -> dict[str, torch.Tensor]:
        """Losses with the old items, then (optionally) update, then read.

        This is the order of the official training step. All memory maths runs
        in fp32 even inside an autocast region: cosine similarities close to 1
        lose too much precision in fp16, which would corrupt top-k assignment.
        """
        batch, channels, height, width = features.shape
        with torch.autocast(device_type=features.device.type, enabled=False):
            queries = self.flatten(features.float())
            compactness, separateness, distances = self.losses(queries)
            if update:
                self.commit(queries)
            retrieved = self.read(queries)
        joined = torch.cat((queries, retrieved), dim=1)
        joined = joined.view(batch, height, width, 2 * channels)
        joined = joined.permute(0, 3, 1, 2).contiguous()
        return {
            "z": joined,
            "compact": compactness,
            "separate": separateness,
            "qf": queries,
            "dist_map": distances.view(batch, height, width),
            "dist": distances.view(batch, height * width).mean(dim=1),
        }
