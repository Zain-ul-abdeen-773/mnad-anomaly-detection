"""Error-map localization and source-resolution crop helpers."""

from __future__ import annotations

import cv2
import numpy as np


def localize(
    error_map: np.ndarray,
    original_hw: tuple[int, int],
    blur_sigma: float = 4.0,
    relative_threshold: float = 0.5,
    absolute_floor: float = 0.0,
    min_area: int = 100,
    padding: float = 0.10,
    confidence_peak: float | None = None,
) -> dict[str, tuple[int, int, int, int] | bool]:
    """Find the highest-error connected region and map its box to source pixels."""
    error_map = np.asarray(error_map, dtype=np.float32)
    if error_map.ndim != 2 or not np.isfinite(error_map).all():
        raise ValueError("error_map must be a finite 2-D array.")
    height, width = original_hw
    if height <= 0 or width <= 0 or min_area < 1 or padding < 0:
        raise ValueError("Invalid image dimensions, min_area or padding.")
    full_frame = (0, 0, width, height)
    blurred = cv2.GaussianBlur(error_map, (0, 0), blur_sigma)
    peak = float(blurred.max(initial=0.0))
    if peak <= 0 or (confidence_peak is not None and peak < confidence_peak):
        return {"box": full_frame, "confident": False}
    mask = (blurred >= max(absolute_floor, relative_threshold * peak)).astype(
        np.uint8
    )
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    candidates = [
        index
        for index in range(1, count)
        if stats[index, cv2.CC_STAT_AREA] >= min_area
    ]
    if not candidates:
        return {"box": full_frame, "confident": False}
    best = max(candidates, key=lambda index: float(blurred[labels == index].sum()))
    x = int(stats[best, cv2.CC_STAT_LEFT])
    y = int(stats[best, cv2.CC_STAT_TOP])
    box_width = int(stats[best, cv2.CC_STAT_WIDTH])
    box_height = int(stats[best, cv2.CC_STAT_HEIGHT])
    x1 = max(0, int(x - box_width * padding))
    y1 = max(0, int(y - box_height * padding))
    x2 = min(error_map.shape[1], int(x + box_width * (1.0 + padding)))
    y2 = min(error_map.shape[0], int(y + box_height * (1.0 + padding)))
    scale_x, scale_y = width / error_map.shape[1], height / error_map.shape[0]
    box = (
        int(x1 * scale_x),
        int(y1 * scale_y),
        int(x2 * scale_x),
        int(y2 * scale_y),
    )
    return {"box": box, "confident": True}


def crop_from_box(
    frame: np.ndarray, box: tuple[int, int, int, int]
) -> np.ndarray:
    """Crop an image safely using an (x1,y1,x2,y2) box."""
    x1, y1, x2, y2 = box
    height, width = frame.shape[:2]
    x1, x2 = max(0, x1), min(width, x2)
    y1, y2 = max(0, y1), min(height, y2)
    if x2 <= x1 or y2 <= y1:
        raise ValueError("The crop box is empty or outside the image.")
    return frame[y1:y2, x1:x2].copy()
