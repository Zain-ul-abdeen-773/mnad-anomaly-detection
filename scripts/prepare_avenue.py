"""Extract CUHK Avenue AVI files into ordered frame folders."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from src.data.dataset import list_frames


def extract_split(source_dir: Path, output_root: Path, split_name: str) -> int:
    videos = sorted(
        path for path in source_dir.iterdir() if path.is_file() and path.suffix.lower() == ".avi"
    )
    if not videos:
        raise FileNotFoundError(f"No AVI files found under {source_dir}")
    total_frames = 0
    for video_index, video_path in enumerate(videos, start=1):
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise OSError(f"Could not open video file {video_path}")
        destination = output_root / split_name / "frames" / f"{video_index:02d}"
        destination.mkdir(parents=True, exist_ok=True)
        frame_index = 0
        try:
            while True:
                success, frame = capture.read()
                if not success:
                    break
                output_path = destination / f"{frame_index:04d}.jpg"
                if not cv2.imwrite(str(output_path), frame):
                    raise OSError(f"Could not write extracted frame {output_path}")
                frame_index += 1
        finally:
            capture.release()
        if frame_index == 0:
            raise ValueError(f"No frames decoded from {video_path}")
        total_frames += frame_index
    return total_frames


def labels_from_masks(
    masks_root: Path, frame_counts: list[int]
) -> np.ndarray:
    """Create video-aligned abnormal-frame labels from per-frame masks."""
    mask_videos = sorted(path for path in masks_root.iterdir() if path.is_dir())
    if len(mask_videos) != len(frame_counts):
        raise ValueError(
            f"Found {len(mask_videos)} mask videos for {len(frame_counts)} test videos."
        )
    labels = []
    for mask_dir, expected_count in zip(mask_videos, frame_counts):
        paths = list_frames(mask_dir)
        if len(paths) != expected_count:
            raise ValueError(
                f"Mask/frame count mismatch in {mask_dir}: {len(paths)} != {expected_count}"
            )
        for path in paths:
            mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise OSError(f"Could not read Avenue mask {path}")
            labels.append(int(np.any(mask != 0)))
    return np.asarray(labels, dtype=np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-videos", type=Path, required=True)
    parser.add_argument("--testing-videos", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("dataset/avenue"))
    parser.add_argument("--masks-root", type=Path, default=None)
    parser.add_argument(
        "--labels-path", type=Path, default=Path("data/frame_labels_avenue.npy")
    )
    args = parser.parse_args()
    training = extract_split(args.training_videos, args.output_root, "training")
    testing = extract_split(args.testing_videos, args.output_root, "testing")
    test_frame_counts = [
        len(list_frames(video_dir))
        for video_dir in sorted(
            path
            for path in (args.output_root / "testing" / "frames").iterdir()
            if path.is_dir()
        )
    ]
    if args.masks_root is not None:
        mask_labels = labels_from_masks(args.masks_root, test_frame_counts)
        args.labels_path.parent.mkdir(parents=True, exist_ok=True)
        if args.labels_path.exists():
            official = np.load(args.labels_path, allow_pickle=False).reshape(-1)
            if not np.array_equal(official, mask_labels):
                print(
                    f"Warning: mask-derived labels disagree with official labels "
                    f"in {args.labels_path}; keeping the official file."
                )
        else:
            np.save(args.labels_path, mask_labels)
            print(f"Wrote Avenue labels derived from masks to {args.labels_path}")
    elif not args.labels_path.exists():
        print(
            f"Official labels are missing at {args.labels_path}; supply --masks-root "
            "with per-frame masks or add the official label array."
        )
    print(f"Extracted Avenue frames: training={training}, testing={testing}")


if __name__ == "__main__":
    main()
