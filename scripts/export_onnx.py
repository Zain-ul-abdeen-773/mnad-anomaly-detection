"""Export the stateless MNAD inference graph to ONNX."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from torch import nn

from src.data.dataset import list_frames, list_videos, load_frame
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
    parser.add_argument("--dataset-root", type=Path, default=Path("dataset"))
    args = parser.parse_args()
    if args.opset < 13:
        raise ValueError("Use ONNX opset 13 or newer.")
    device = torch.device("cpu")
    checkpoint = load_checkpoint(args.checkpoint, device)
    config = checkpoint["config"]
    model = MNAD.from_config(config).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    channels = 12 if config["variant"] == "pred" else 3
    # Use an ordinary normal-training window in the model's actual input domain
    # for parity. Unbounded random tensors can trigger different saturated
    # decoder paths and do not represent the frames this model consumes.
    training_dir = args.dataset_root / config["dataset"] / "training" / "frames"
    videos = list_videos(training_dir)
    if not videos:
        raise FileNotFoundError(f"No training videos found under {training_dir}")
    frames = list_frames(training_dir / videos[0])[: int(config["t_length"])]
    window = torch.cat([load_frame(path, int(config["img_size"])) for path in frames])
    dummy = window[:channels].unsqueeze(0)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    wrapper = ExportWrapper(model)
    with torch.no_grad():
        expected = wrapper(dummy)
    torch.onnx.export(
        wrapper,
        dummy,
        args.output,
        opset_version=args.opset,
        input_names=["x"],
        output_names=["out", "dist_map"],
    )
    session = ort.InferenceSession(
        str(args.output), providers=["CPUExecutionProvider"]
    )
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
            f"{maximum_difference:.6g} >= 1e-3; outputs: {differences}"
        )
    print(f"Exported ONNX model to {args.output}")


if __name__ == "__main__":
    main()
