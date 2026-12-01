"""Validate dataset layout, labels, frame windows and preprocessing output."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data.dataset import WindowDataset, list_frames, list_videos


EXPECTED_PED2_LENGTHS = [180, 180, 150, 180, 150, 180, 180, 180, 120, 150, 180, 180]


def _count_split(split_dir: Path) -> tuple[list[str], list[int]]:
    names = list_videos(split_dir)
    if not names:
        raise ValueError(f"No video directories found under {split_dir}")
    lengths = [len(list_frames(split_dir / name)) for name in names]
    if any(length == 0 for length in lengths):
        raise ValueError(f"Empty video found under {split_dir}")
    return names, lengths


def _sample_frame(
    dataset: WindowDataset, index: int, frame_in_window: int = 0
) -> np.ndarray:
    window = dataset[index]
    start = frame_in_window * 3
    frame = window[start : start + 3].permute(1, 2, 0).numpy()
    return np.clip((frame + 1.0) / 2.0, 0.0, 1.0)


def check_dataset(dataset_root: Path, dataset_name: str, data_dir: Path) -> Path:
    dataset_dir = dataset_root / dataset_name
    train_names, train_lengths = _count_split(dataset_dir / "training" / "frames")
    test_names, test_lengths = _count_split(dataset_dir / "testing" / "frames")
    labels_path = data_dir / f"frame_labels_{dataset_name}.npy"
    if not labels_path.is_file():
        raise FileNotFoundError(f"Official frame labels are required: {labels_path}")
    labels = np.load(labels_path, allow_pickle=False).reshape(-1)
    total_test_frames = sum(test_lengths)
    if len(labels) != total_test_frames:
        raise ValueError(
            f"{dataset_name}: {len(labels)} labels do not match "
            f"{total_test_frames} test frames."
        )
    if not np.isin(labels, (0, 1)).all():
        raise ValueError("Frame labels must contain only 0 (normal) and 1 (abnormal).")
    if dataset_name == "ped2" and len(test_lengths) == 12:
        if test_lengths != EXPECTED_PED2_LENGTHS:
            print(
                "Warning: Ped2 test lengths differ from the prompt fallback; "
                "verify against the official labels and record the deviation."
            )

    t_length = 5
    train_data = WindowDataset(
        dataset_dir / "training" / "frames", t_length, size=256
    )
    test_data = WindowDataset(
        dataset_dir / "testing" / "frames", t_length, size=256
    )
    recon_data = WindowDataset(
        dataset_dir / "training" / "frames", t_length=1, size=256
    )
    sample = train_data[0]
    if sample.shape != (15, 256, 256):
        raise AssertionError(f"Unexpected prediction sample shape: {tuple(sample.shape)}")
    if float(sample.min()) < -1.0 or float(sample.max()) > 1.0:
        raise AssertionError("Preprocessed sample is outside [-1,1].")
    recon_sample = recon_data[0]
    if recon_sample.shape != (3, 256, 256):
        raise AssertionError(
            f"Unexpected reconstruction sample shape: {tuple(recon_sample.shape)}"
        )
    if float(recon_sample.min()) < -1.0 or float(recon_sample.max()) > 1.0:
        raise AssertionError("Reconstruction sample is outside [-1,1].")
    if len(test_data) != total_test_frames - 4 * len(test_names):
        raise AssertionError("Prediction-window count does not match test frame counts.")
    abnormal_target = None
    label_start = 0
    for video_name, frame_count in zip(test_names, test_lengths):
        video_labels = labels[label_start : label_start + frame_count]
        abnormal_indices = np.flatnonzero(video_labels)
        usable = abnormal_indices[abnormal_indices >= 4]
        if usable.size:
            target_index = int(usable[0])
            sample_start = target_index - 4
            window_index = test_data.index.index((video_name, sample_start))
            abnormal_target = (window_index, 4)
            break
        label_start += frame_count
    if abnormal_target is None:
        raise ValueError(
            f"{dataset_name} labels contain no abnormal target frame available "
            "to the prediction sample grid."
        )

    output_dir = Path("results") / "data_check"
    output_dir.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(2, 8, figsize=(16, 5))
    for column in range(8):
        axes[0, column].imshow(_sample_frame(train_data, min(column, len(train_data) - 1)))
        axes[0, column].axis("off")
        if column == 0:
            test_index, target_position = abnormal_target
            test_frame = _sample_frame(test_data, test_index, target_position)
        else:
            test_frame = _sample_frame(
                test_data, min(column, len(test_data) - 1), frame_in_window=4
            )
        axes[1, column].imshow(test_frame)
        axes[1, column].axis("off")
    axes[0, 0].set_ylabel("Training")
    axes[1, 0].set_ylabel("Testing")
    figure.suptitle(f"{dataset_name}: first frames from sample windows")
    figure.tight_layout()
    figure_path = output_dir / f"{dataset_name}_sample_grid.png"
    figure.savefig(figure_path, dpi=150)
    plt.close(figure)
    print(
        f"{dataset_name}: train videos={len(train_names)}, "
        f"train frames={sum(train_lengths)}, test videos={len(test_names)}, "
        f"test frames={total_test_frames}, labels={len(labels)}, "
        f"prediction windows={len(train_data)} train / {len(test_data)} test"
    )
    print(f"Sample grid: {figure_path}")
    return figure_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("dataset"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--dataset", choices=("ped2", "avenue", "all"), default="all")
    args = parser.parse_args()
    names = ("ped2", "avenue") if args.dataset == "all" else (args.dataset,)
    for name in names:
        check_dataset(args.dataset_root, name, args.data_dir)


if __name__ == "__main__":
    main()
