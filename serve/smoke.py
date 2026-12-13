"""Smoke test of the served models: resolve (and verify) each one, then score a short clip.

    python -m serve.smoke            # downloads missing assets from the GitHub Releases
    python -m serve.smoke --offline  # local files only

Exit status 1 if a model cannot be resolved or its scores are malformed. This checks that the
released files load and run end to end on a CPU; it says nothing about accuracy, which the
registry records from the full evaluation.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

from scripts.run_on_video import process_video
from serve.models import http_download, resolve

FPS = {"ped2": 15.0, "avenue": 25.0}


def synthetic_clip(folder: Path, frames: int = 12, size: tuple[int, int] = (240, 160)) -> Path:
    """A grey corridor with a square walking across it."""
    folder.mkdir(parents=True, exist_ok=True)
    for index in range(frames):
        frame = np.full((size[1], size[0], 3), 120, dtype=np.uint8)
        x = 10 + index * (size[0] - 40) // frames
        cv2.rectangle(frame, (x, 60), (x + 20, 100), (40, 40, 40), -1)
        cv2.imwrite(str(folder / f"{index:04d}.png"), frame)
    return folder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    models = resolve(download=None if args.offline else http_download)
    failures = 0
    with tempfile.TemporaryDirectory() as temp:
        clip = synthetic_clip(Path(temp) / "clip")
        for name, model in models.items():
            result = process_video(clip, model.checkpoint, model.calibration, output_dir=Path(temp) / "out",
                                   frame_fps=FPS.get(model.dataset, 15.0))
            scores = np.asarray(result["scores"])
            ok = (len(scores) == result["frames"] - result["frame_offset"] and np.isfinite(scores).all()
                  and scores.min() >= 0.0 and scores.max() <= 1.0
                  and Path(result["annotated_video"]).is_file())
            failures += not ok
            print(f"{'ok  ' if ok else 'FAIL'} {name}@{model.version}: {len(scores)} scores in "
                  f"[{scores.min():.3f}, {scores.max():.3f}], {result['alert_count']} alerts, "
                  f"{result['fps']:.1f} frames/s")
    if not models:
        print("FAIL no production model in the registry")
        failures += 1
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
