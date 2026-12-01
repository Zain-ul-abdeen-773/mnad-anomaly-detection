from pathlib import Path

import cv2
import numpy as np
import pytest


@pytest.fixture
def mini_dataset(tmp_path: Path) -> tuple[Path, Path]:
    """Create tiny, deterministic frame folders and aligned anomaly labels."""
    root = tmp_path / "dataset"
    for split in ("training", "testing"):
        for video in ("01", "02"):
            directory = root / "ped2" / split / "frames" / video
            directory.mkdir(parents=True)
            for frame_index in range(8):
                image = np.zeros((32, 40, 3), dtype=np.uint8)
                image[:, :, 1] = frame_index * 10
                image[8:16, 10 + frame_index : 18 + frame_index, 2] = 220
                if split == "testing" and video == "02" and 4 <= frame_index <= 6:
                    image[4:24, 4:24, 0] = 255
                target = directory / f"{frame_index:04d}.jpg"
                assert cv2.imwrite(str(target), image)
    labels = np.zeros(16, dtype=np.uint8)
    labels[8 + 4 : 8 + 7] = 1
    label_path = tmp_path / "frame_labels_ped2.npy"
    np.save(label_path, labels)
    return root, label_path
