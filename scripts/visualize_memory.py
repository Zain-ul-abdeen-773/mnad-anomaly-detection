"""Create descriptive memory maps on selected Ped2 test frames."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.data.dataset import list_frames, list_videos, load_frame
from src.models.mnad import MNAD
from src.utils.io import load_checkpoint
from src.viz.memory_viz import item_maps, item_similarity


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, default=Path("dataset"))
    parser.add_argument("--labels", type=Path, default=Path("data/frame_labels_ped2.npy"))
    parser.add_argument("--output", type=Path, default=Path("report/figures/memory_maps.png"))
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = load_checkpoint(args.checkpoint, device)
    config = checkpoint["config"]
    model = MNAD.from_config(config).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    test_dir = args.dataset_root / "ped2" / "testing" / "frames"
    labels = np.load(args.labels).reshape(-1)
    videos = list_videos(test_dir)
    lengths = [len(list_frames(test_dir / video)) for video in videos]
    picks: list[tuple[str, int, bool]] = []
    offset = 0
    for video, length in zip(videos, lengths):
        local = labels[offset:offset + length]
        abnormal = np.flatnonzero(local > 0)
        normal = np.flatnonzero(local == 0)
        if len(normal):
            picks.append((video, int(normal[len(normal) // 2]), False))
        if len(abnormal):
            picks.append((video, int(abnormal[len(abnormal) // 2]), True))
        offset += length
    # Spread selections across videos and avoid an unreadable figure.
    picks = picks[:8]
    all_usage = {False: np.zeros(int(config["num_items"]), dtype=np.int64),
                 True: np.zeros(int(config["num_items"]), dtype=np.int64)}
    samples = []
    for video, target_frame, is_anomaly in picks:
        start = max(0, target_frame - 4)
        frames = list_frames(test_dir / video)
        window = torch.cat([load_frame(path, int(config["img_size"]))
                            for path in frames[start:start + 4]], dim=0)[None].to(device)
        attention, assignment = item_maps(model, window)
        counts = np.bincount(assignment.ravel(), minlength=int(config["num_items"]))
        all_usage[is_anomaly] += counts
        image = load_frame(frames[target_frame], int(config["img_size"]))
        image = ((image.permute(1, 2, 0).numpy() + 1) / 2).clip(0, 1)
        samples.append((video, target_frame, is_anomaly, image, assignment,
                        attention.max(axis=0)))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(len(samples), 3, figsize=(11, max(4, 3.0 * len(samples))),
                             squeeze=False)
    for row, (video, frame, anomaly, image, assignment, attention) in enumerate(samples):
        axes[row, 0].imshow(image)
        label = "anomaly label" if anomaly else "normal label"
        axes[row, 0].set_title(f"{video} frame {frame} · {label}", fontsize=9, pad=4)
        axes[row, 1].imshow(image)
        axes[row, 1].imshow(assignment, cmap="tab20", alpha=0.55,
                            interpolation="nearest")
        axes[row, 1].set_title("Nearest memory item", fontsize=9, pad=4)
        low, high = float(attention.min()), float(attention.max())
        axes[row, 2].imshow(attention, cmap="magma", vmin=low,
                            vmax=max(high, low + 1e-6))
        axes[row, 2].set_title("Max item attention (local scale)", fontsize=9, pad=4)
        for axis in axes[row]:
            axis.axis("off")
    fig.suptitle("Memory responses on labeled Ped2 test frames (descriptive only)",
                 fontsize=12, y=0.998)
    fig.tight_layout(rect=(0, 0, 1, 0.99), h_pad=1.0)
    fig.savefig(args.output, dpi=160)
    plt.close(fig)

    usage_path = args.output.with_name("memory_item_usage.png")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for axis, key, title in zip(axes, (False, True), ("Normal-labeled", "Anomaly-labeled")):
        axis.bar(np.arange(len(all_usage[key])), all_usage[key])
        axis.set(title=title, xlabel="Memory item", ylabel="Assigned spatial locations")
    fig.tight_layout()
    fig.savefig(usage_path, dpi=160)
    plt.close(fig)
    similarity_path = args.output.with_name("memory_item_similarity.png")
    fig, axis = plt.subplots(figsize=(5, 4))
    matrix = item_similarity(model)
    image = axis.imshow(matrix, vmin=-1, vmax=1, cmap="coolwarm")
    axis.set(title="Cosine similarity between learned memory items",
             xlabel="Memory item", ylabel="Memory item")
    fig.colorbar(image, ax=axis, label="Cosine similarity")
    fig.tight_layout()
    fig.savefig(similarity_path, dpi=160)
    plt.close(fig)
    print(args.output, usage_path, similarity_path)


if __name__ == "__main__":
    main()
