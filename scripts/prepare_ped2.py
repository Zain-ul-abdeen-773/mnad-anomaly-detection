"""Convert raw UCSD Ped2 TIFF folders into numerically ordered frame folders."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import cv2
import numpy as np

PED2_ABNORMAL_RANGES = [
    (61, 180),
    (95, 180),
    (1, 146),
    (31, 180),
    (1, 129),
    (1, 159),
    (46, 180),
    (1, 180),
    (1, 120),
    (1, 150),
    (1, 180),
    (88, 180),
]
PED2_FALLBACK_LENGTHS = [180, 180, 150, 180, 150, 180, 180, 180, 120, 150, 180, 180]


def _numbered_directories(root: Path, prefix: str) -> list[Path]:
    pattern = re.compile(rf"^{prefix}(\d+)$", re.IGNORECASE)
    matches = [
        (int(match.group(1)), path)
        for path in root.iterdir()
        if path.is_dir() and (match := pattern.match(path.name))
    ]
    return [path for _, path in sorted(matches)]


def convert_split(source_root: Path, output_root: Path, source_prefix: str, split_name: str) -> int:
    videos = _numbered_directories(source_root, source_prefix)
    if not videos:
        raise FileNotFoundError(
            f"No {source_prefix}<number> directories found under {source_root}"
        )
    total_frames = 0
    for video_index, video_dir in enumerate(videos, start=1):
        frames = sorted(
            (path for path in video_dir.iterdir() if path.suffix.lower() in {".tif", ".tiff"}),
            key=lambda path: int(path.stem),
        )
        if not frames:
            raise ValueError(f"No TIFF frames found in {video_dir}")
        destination = output_root / split_name / "frames" / f"{video_index:02d}"
        destination.mkdir(parents=True, exist_ok=True)
        for frame_index, frame_path in enumerate(frames):
            image = cv2.imread(str(frame_path), cv2.IMREAD_UNCHANGED)
            if image is None:
                raise OSError(f"Could not read TIFF frame {frame_path}")
            output_path = destination / f"{frame_index:04d}.png"
            if not cv2.imwrite(str(output_path), image):
                raise OSError(f"Could not write converted frame {output_path}")
        total_frames += len(frames)
    return total_frames


def fallback_labels() -> np.ndarray:
    """Build the documented Ped2 fallback labels (1-indexed inclusive ranges)."""
    labels = []
    for (first, last), length in zip(
        PED2_ABNORMAL_RANGES, PED2_FALLBACK_LENGTHS
    ):
        labels.append(
            np.asarray(
                [int(first <= frame <= last) for frame in range(1, length + 1)],
                dtype=np.uint8,
            )
        )
    return np.concatenate(labels)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("dataset/ped2"))
    parser.add_argument(
        "--labels-path", type=Path, default=Path("data/frame_labels_ped2.npy")
    )
    args = parser.parse_args()
    training = convert_split(args.source_root, args.output_root, "Train", "training")
    testing = convert_split(args.source_root, args.output_root, "Test", "testing")
    test_videos = _numbered_directories(args.source_root, "Test")
    actual_lengths = []
    for video_dir in test_videos:
        actual_lengths.append(
            sum(
                path.suffix.lower() in {".tif", ".tiff"}
                for path in video_dir.iterdir()
            )
        )
    if actual_lengths != PED2_FALLBACK_LENGTHS:
        print(
            "Warning: raw Ped2 test lengths differ from the documented fallback "
            "labels; verify the official labels before evaluation."
        )
    labels = fallback_labels()
    args.labels_path.parent.mkdir(parents=True, exist_ok=True)
    if args.labels_path.exists():
        official = np.load(args.labels_path, allow_pickle=False).reshape(-1)
        if not np.array_equal(official, labels):
            print(
                f"Warning: fallback labels disagree with official labels in "
                f"{args.labels_path}; keeping the official file."
            )
    else:
        if actual_lengths != PED2_FALLBACK_LENGTHS:
            raise ValueError(
                "Refusing to write fallback labels because actual Ped2 test "
                "video lengths do not match the documented label ranges."
            )
        np.save(args.labels_path, labels)
        print(f"Wrote fallback Ped2 labels to {args.labels_path}")
    print(f"Converted Ped2 frames: training={training}, testing={testing}")


if __name__ == "__main__":
    main()
