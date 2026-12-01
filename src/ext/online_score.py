"""Causally calibrated score normalization for streaming inference."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ScoreCalibration:
    """Normal-only percentile bounds computed from held-out normal footage."""

    psnr_low: float
    psnr_high: float
    distance_low: float
    distance_high: float
    score_lambda: float = 0.6

    @staticmethod
    def _scale(value: float, lower: float, upper: float) -> float:
        if upper <= lower:
            raise ValueError("Calibration upper bound must exceed lower bound.")
        return min(1.0, max(0.0, (value - lower) / (upper - lower)))

    def score(self, psnr: float, distance: float | None) -> float:
        psnr_normal = self._scale(psnr, self.psnr_low, self.psnr_high)
        if distance is None:
            return 1.0 - psnr_normal
        distance_normal = self._scale(
            distance, self.distance_low, self.distance_high
        )
        return self.score_lambda * (1.0 - psnr_normal) + (
            1.0 - self.score_lambda
        ) * distance_normal
