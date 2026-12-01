"""Shared deterministic seed setup."""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seed(seed: int = 2020, deterministic: bool = False) -> None:
    """Seed Python, NumPy and PyTorch; optionally select deterministic kernels."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def seed_worker(worker_id: int) -> None:
    """Seed DataLoader workers from the generator-provided PyTorch seed."""
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)
