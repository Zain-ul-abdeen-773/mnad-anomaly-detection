"""Deterministic camera-condition perturbations for robustness evaluation."""

from __future__ import annotations

import cv2
import numpy as np


def perturb_frame(
    image: np.ndarray,
    kind: str,
    level: float,
    seed: int,
) -> np.ndarray:
    """Perturb an RGB uint8 frame without modifying its input array."""
    rng = np.random.default_rng(seed)
    if kind == "noise":
        unit = image.astype(np.float32) / 255.0
        unit += rng.normal(0.0, level, size=unit.shape).astype(np.float32)
        return np.clip(unit * 255.0, 0, 255).astype(np.uint8)
    if kind == "brightness":
        return np.clip(image.astype(np.float32) * level, 0, 255).astype(np.uint8)
    if kind == "blur":
        kernel = int(level)
        if kernel < 1 or kernel % 2 == 0:
            raise ValueError("blur level must be a positive odd kernel size.")
        return cv2.GaussianBlur(image, (kernel, kernel), 0)
    if kind == "jpeg":
        quality = int(level)
        if not 0 <= quality <= 100:
            raise ValueError("JPEG quality must be in [0,100].")
        ok, encoded = cv2.imencode(
            ".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality]
        )
        if not ok:
            raise RuntimeError("OpenCV failed to encode the perturbed JPEG frame.")
        decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if decoded is None:
            raise RuntimeError("OpenCV failed to decode the perturbed JPEG frame.")
        return cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
    raise ValueError(f"Unsupported perturbation kind: {kind}")
