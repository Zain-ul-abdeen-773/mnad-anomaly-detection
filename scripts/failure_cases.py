"""Select fixed-rule Ped2 false-positive and false-negative score examples."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src.data.dataset import list_frames, list_videos


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, default=Path("dataset"))
    parser.add_argument("--labels", type=Path, default=Path("data/frame_labels_ped2.npy"))
    parser.add_argument("--output", type=Path, default=Path("report/figures/failure_cases.png"))
    parser.add_argument("--per-class", type=int, default=3)
    args = parser.parse_args()
    with np.load(args.scores, allow_pickle=False) as archive:
        labels = archive["labels"].reshape(-1)
        scores = archive["scores"].reshape(-1)
        score_arrays = {key: archive[key] for key in archive.files if key.endswith("__score")}
    official = np.load(args.labels).reshape(-1)
    test_root = args.dataset_root / "ped2" / "testing" / "frames"
    videos = list_videos(test_root)
    lengths = [len(list_frames(test_root / video)) for video in videos]
    offset = 0
    rows = []
    for video, length in zip(videos, lengths):
        paths = list_frames(test_root / video)
        values = score_arrays[f"{video}__score"]
        local_labels = official[offset + 4:offset + length]
        if len(values) != len(local_labels):
            raise ValueError(f"Score/label alignment failed for {video}.")
        rows.extend((float(values[i]), video, int(i + 4), int(local_labels[i]))
                    for i in range(len(values)))
        offset += length
    negatives = sorted((row for row in rows if row[3] == 0), reverse=True)[:args.per_class]
    positives = sorted((row for row in rows if row[3] == 1))[:args.per_class]
    selected = negatives + positives
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(len(selected), 1,
                               figsize=(8, max(3, len(selected) * 2.1)), squeeze=False)
    for axis, (score, video, frame_index, label) in zip(axes[:, 0], selected):
        frame_path = list_frames(test_root / video)[frame_index]
        axis.imshow(Image.open(frame_path).convert("RGB"))
        kind = "high-scoring normal" if label == 0 else "low-scoring anomaly"
        axis.set_title(f"{kind}: {video}, frame index {frame_index}, score {score:.3f}",
                       loc="left", fontsize=9)
        axis.axis("off")
    figure.suptitle("Fixed rule: top 3 normal scores and bottom 3 anomaly scores")
    figure.tight_layout()
    figure.savefig(args.output, dpi=160, bbox_inches="tight")
    plt.close(figure)
    print(args.output)


if __name__ == "__main__":
    main()
