"""Measure model-only inference speed on the selected device."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from src.models.mnad import MNAD
from src.utils.io import load_checkpoint


@torch.no_grad()
def benchmark(
    model: MNAD,
    device: torch.device,
    channels: int,
    warmup: int = 30,
    iterations: int = 200,
    amp: bool = False,
) -> dict[str, float | str]:
    if warmup < 0 or iterations < 1:
        raise ValueError("warmup must be non-negative and iterations positive.")
    model.eval()
    tensor = torch.randn(1, channels, 256, 256, device=device)
    use_amp = amp and device.type == "cuda"
    for _ in range(warmup):
        with torch.autocast(device_type=device.type, enabled=use_amp):
            model(tensor, update_memory=False)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    for _ in range(iterations):
        with torch.autocast(device_type=device.type, enabled=use_amp):
            model(tensor, update_memory=False)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    milliseconds = (time.perf_counter() - started) * 1000.0 / iterations
    return {
        "ms_per_frame": milliseconds,
        "fps": 1000.0 / milliseconds,
        "device": str(device),
        "precision": "amp" if use_amp else "fp32",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--amp", action="store_true")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = load_checkpoint(args.checkpoint, device)
    config = checkpoint["config"]
    model = MNAD(
        variant=config["variant"],
        num_items=config["num_items"],
        fdim=config["fdim"],
        tau=config.get("tau", 1.0),
        use_memory=config["use_memory"],
        margin=config.get("margin", 1.0),
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    result = benchmark(
        model,
        device,
        12 if config["variant"] == "pred" else 3,
        args.warmup,
        args.iterations,
        args.amp,
    )
    result["gpu"] = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    result["checkpoint"] = str(args.checkpoint)
    output_path = args.output or Path("results") / Path(args.checkpoint).parent.name / "speed.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
