"""Configuration, checkpoint and JSON helpers."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import torch
import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    """Read and validate a YAML experiment configuration."""
    with Path(path).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Expected a YAML mapping in {path}.")
    required = {
        "dataset",
        "variant",
        "use_memory",
        "num_items",
        "fdim",
        "t_length",
        "img_size",
        "batch_size",
        "epochs",
        "lr",
        "seed",
    }
    missing = required - config.keys()
    if missing:
        raise ValueError(f"Configuration is missing keys: {', '.join(sorted(missing))}")
    if config["variant"] not in {"pred", "recon"}:
        raise ValueError("variant must be 'pred' or 'recon'.")
    expected_length = 5 if config["variant"] == "pred" else 1
    if config["t_length"] != expected_length:
        raise ValueError(
            f"{config['variant']} requires t_length={expected_length}, "
            f"got {config['t_length']}."
        )
    return config


def save_json(path: str | Path, payload: Any) -> None:
    """Write JSON atomically so an interrupted run does not leave partial JSON."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, allow_nan=False)
        handle.write("\n")
    os.replace(temporary, target)


def load_checkpoint(path: str | Path, device: torch.device) -> dict[str, Any]:
    """Load a state-dict checkpoint using PyTorch's restricted unpickler."""
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        checkpoint = torch.load(path, map_location=device)
    if not isinstance(checkpoint, dict) or "model" not in checkpoint:
        raise ValueError(f"Unsupported checkpoint format: {path}")
    return checkpoint


def git_revision() -> str:
    """Return a short git revision without requiring Git to be initialized."""
    import subprocess

    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "no-git"
