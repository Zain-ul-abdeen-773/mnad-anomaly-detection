from pathlib import Path

import cv2
import numpy as np

from scripts.prepare_avenue import labels_from_masks
from scripts.prepare_ped2 import (
    PED2_FALLBACK_LENGTHS,
    _numbered_directories,
    convert_split,
    fallback_labels,
)


def test_ped2_fallback_label_length_and_range_boundaries():
    labels = fallback_labels()
    assert len(labels) == sum(PED2_FALLBACK_LENGTHS) == 2010
    assert labels[0] == 0
    assert labels[60] == 1
    assert labels[180 + 93] == 0
    assert labels[180 + 94] == 1


def test_ped2_conversion_uses_numeric_video_and_frame_order(tmp_path: Path):
    source = tmp_path / "raw"
    output = tmp_path / "output"
    for video_name in ("Train010", "Train002"):
        video_dir = source / video_name
        video_dir.mkdir(parents=True)
        for frame_name, value in (("10.tif", 10), ("2.tif", 2)):
            image = np.full((8, 8), value, dtype=np.uint8)
            assert cv2.imwrite(str(video_dir / frame_name), image)
    assert [path.name for path in _numbered_directories(source, "Train")] == [
        "Train002",
        "Train010",
    ]
    assert convert_split(source, output, "Train", "training") == 4
    converted = output / "training" / "frames" / "01"
    assert sorted(path.name for path in converted.iterdir()) == [
        "0000.png",
        "0001.png",
    ]
    assert cv2.imread(str(converted / "0000.png"), cv2.IMREAD_GRAYSCALE).mean() == 2


def test_avenue_masks_produce_video_ordered_frame_labels(tmp_path: Path):
    masks = tmp_path / "masks"
    for name in ("01", "02"):
        directory = masks / name
        directory.mkdir(parents=True)
        for index in range(2):
            image = np.zeros((8, 8), dtype=np.uint8)
            if name == "02" and index == 1:
                image[2:4, 2:4] = 255
            assert cv2.imwrite(str(directory / f"{index:04d}.png"), image)
    labels = labels_from_masks(masks, [2, 2])
    np.testing.assert_array_equal(labels, [0, 0, 0, 1])


def test_avenue_mask_frame_count_mismatch_fails_clearly(tmp_path: Path):
    import pytest

    masks = tmp_path / "masks"
    masks.mkdir()
    (masks / "01").mkdir()
    with pytest.raises(ValueError, match="mask videos"):
        labels_from_masks(masks, [1, 1])
