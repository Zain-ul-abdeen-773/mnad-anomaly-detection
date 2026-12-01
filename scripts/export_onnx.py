"""Export the stateless MNAD inference graph to ONNX."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from torch import nn

from src.models.mnad import MNAD
from src.utils.io import load_checkpoint


class ExportWrapper(nn.Module):
    """Expose tensor outputs instead of the model's training/evaluation dict."""

    def __init__(self, model: MNAD) -> None:
        super().__init__()
        self.model = model

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        result = self.model(inputs, update_memory=False)
        distance_map = result["dist_map"]
        if distance_map is None:
            distance_map = result["out"].new_zeros(
                result["out"].shape[0], 32, 32
            )
        return result["out"], distance_map


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", type=Path, default=Path("mnad.onnx"))
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()
    if args.opset < 13:
        raise ValueError("Use ONNX opset 13 or newer.")
    device = torch.device("cpu")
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
    model.eval()
    channels = 12 if config["variant"] == "pred" else 3
    dummy = torch.randn(1, channels, 256, 256)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        ExportWrapper(model),
        dummy,
        args.output,
        opset_version=args.opset,
        input_names=["x"],
        output_names=["out", "dist_map"],
    )
    session = ort.InferenceSession(
        str(args.output), providers=["CPUExecutionProvider"]
    )
    with torch.no_grad():
        expected = ExportWrapper(model)(dummy)
    actual = session.run(
        ["out", "dist_map"], {"x": dummy.cpu().numpy()}
    )
    differences = [
        float(np.max(np.abs(reference.cpu().numpy() - exported)))
        for reference, exported in zip(expected, actual)
    ]
    maximum_difference = max(differences)
    if maximum_difference >= 1e-3:
        raise RuntimeError(
            f"ONNX parity check failed: max absolute difference "
            f"{maximum_difference:.6g} >= 1e-3"
        )
    print(f"Exported ONNX model to {args.output}")


if __name__ == "__main__":
    main()
