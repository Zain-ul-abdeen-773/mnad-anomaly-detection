"""Video-frame loading and sliding-window datasets."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def list_videos(split_dir: str | Path) -> list[str]:
    root = Path(split_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Video split directory does not exist: {root}")
    return sorted(path.name for path in root.iterdir() if path.is_dir())


def list_frames(video_dir: str | Path) -> list[Path]:
    root = Path(video_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Video frame directory does not exist: {root}")
    paths = [path for path in root.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES]
    try:
        paths.sort(key=lambda path: int(path.stem))
    except ValueError as exc:
        raise ValueError(f"Frame filenames must have numeric stems in {root}.") from exc
    return paths


def load_frame(path: str | Path, size: int | tuple[int, int] = 256) -> torch.Tensor:
    """Load BGR/grayscale input as normalized RGB tensor (3,H,W) in [-1,1]."""
    image = cv2.imread(os.fspath(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"OpenCV could not read frame: {path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    target_size = (size, size) if isinstance(size, int) else (size[1], size[0])
    image = cv2.resize(image, target_size, interpolation=cv2.INTER_LINEAR)
    image = image.astype(np.float32) / 127.5 - 1.0
    return torch.from_numpy(image).permute(2, 0, 1).contiguous()


class WindowDataset(Dataset[torch.Tensor]):
    """Sliding windows that never cross a video boundary."""

    def __init__(
        self,
        split_dir: str | Path,
        t_length: int,
        size: int | tuple[int, int] = 256,
        videos: Sequence[str] | None = None,
    ) -> None:
        if t_length < 1:
            raise ValueError("t_length must be at least one.")
        self.t_length = t_length
        self.size = size
        names = list(videos) if videos is not None else list_videos(split_dir)
        self.frames = {
            name: list_frames(Path(split_dir) / name) for name in names
        }
        short = [name for name, frames in self.frames.items() if len(frames) < t_length]
        if short:
            raise ValueError(
                f"Videos shorter than t_length={t_length}: {', '.join(short)}"
            )
        self.index = [
            (name, start)
            for name in names
            for start in range(len(self.frames[name]) - t_length + 1)
        ]

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, index: int) -> torch.Tensor:
        video, start = self.index[index]
        window = self.frames[video][start : start + self.t_length]
        return torch.cat([load_frame(path, self.size) for path in window], dim=0)
