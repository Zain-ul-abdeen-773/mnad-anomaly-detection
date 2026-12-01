"""Memory assignment and attention map extraction."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from src.models.mnad import MNAD


@torch.no_grad()
def item_maps(
    model: MNAD, inputs: torch.Tensor
) -> tuple[np.ndarray, np.ndarray]:
    """Return per-item soft attention (M,H,W) and nearest assignment (H,W)."""
    if not model.use_memory or model.memory is None:
        raise ValueError("Memory maps require a memory-enabled MNAD model.")
    if inputs.shape[0] != 1:
        raise ValueError("Memory visualization expects a single input window.")
    model.eval()
    features, _ = model.encoder(inputs)
    queries = model.memory.flatten(features)
    similarities = queries @ model.memory.items.t()
    height, width = features.shape[-2:]
    attention = F.softmax(similarities, dim=1).t().reshape(-1, height, width)
    assignments = similarities.argmax(dim=1).reshape(height, width)
    return attention.cpu().numpy(), assignments.cpu().numpy()


def item_similarity(model: MNAD) -> np.ndarray:
    """Return the cosine-similarity matrix of the normalized memory items."""
    if not model.use_memory or model.memory is None:
        raise ValueError("Memory similarity requires a memory-enabled model.")
    items = F.normalize(model.memory.items.detach().float(), dim=1)
    return (items @ items.t()).cpu().numpy()
