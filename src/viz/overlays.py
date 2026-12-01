"""Rendering helpers for anomaly localization and annotated frames."""

from __future__ import annotations

import cv2
import numpy as np


def draw_box(
    frame: np.ndarray,
    box: tuple[int, int, int, int],
    label: str | None = None,
    color: tuple[int, int, int] = (0, 0, 255),
) -> np.ndarray:
    """Return a copy with an alert rectangle and optional label."""
    result = frame.copy()
    x1, y1, x2, y2 = box
    cv2.rectangle(result, (x1, y1), (x2, y2), color, thickness=2)
    if label:
        cv2.putText(
            result,
            label,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )
    return result
