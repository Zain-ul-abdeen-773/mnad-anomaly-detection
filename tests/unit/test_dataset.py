from pathlib import Path

import numpy as np
import pytest

from src.data.dataset import WindowDataset, list_frames, list_videos, load_frame


def test_window_counts_and_video_boundaries(mini_dataset):
    root, _ = mini_dataset
    split = root / "ped2" / "training" / "frames"
    dataset = WindowDataset(split, t_length=5, size=32)
    assert len(dataset) == 8
    assert dataset.index == [
        ("01", 0), ("01", 1), ("01", 2), ("01", 3),
        ("02", 0), ("02", 1), ("02", 2), ("02", 3),
    ]
    assert dataset[0].shape == (15, 32, 32)
    assert float(dataset[0].min()) >= -1.0
    assert float(dataset[0].max()) <= 1.0


def test_numeric_frame_order_handles_four_digit_indices(mini_dataset, tmp_path: Path):
    root, _ = mini_dataset
    video = root / "ped2" / "training" / "frames" / "ordered"
    video.mkdir()
    for name in ("1000.jpg", "0101.jpg", "0002.jpg"):
        (video / name).touch()
    assert [path.stem for path in list_frames(video)] == ["0002", "0101", "1000"]


def test_frame_loader_raises_on_unreadable_input(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_frame(tmp_path / "missing.jpg")


def test_invalid_nonnumeric_frame_name_is_rejected(tmp_path: Path):
    video = tmp_path / "video"
    video.mkdir()
    (video / "frame-a.jpg").touch()
    with pytest.raises(ValueError, match="numeric stems"):
        list_frames(video)


def test_video_listing_is_sorted(mini_dataset):
    root, _ = mini_dataset
    split = root / "ped2" / "training" / "frames"
    assert list_videos(split) == ["01", "02"]
