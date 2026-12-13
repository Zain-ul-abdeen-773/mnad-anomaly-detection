"""E4: robustness of trained checkpoints to camera corruptions (brief Section 10.6).

Every frame of the Ped2 test videos (inputs and targets alike, as a camera would)
is perturbed at each level of the brief's grid; the unchanged evaluator then
scores each checkpoint. Noise is seeded per frame, so every model sees the same
corrupted frames. Nothing is trained. An evaluation whose ``metrics.json``
exists is reused, so new checkpoints (for example the E13 robust-training run)
can be added later without repeating the rest.

Levels (brief): noise sigma 0.02/0.05/0.10; brightness x0.6/0.8/1.2/1.5;
Gaussian blur kernel 3/5/9; JPEG quality 70/40/20. The clean row is each run's
logged evaluation.

Writes ``results/ablations/E4.csv`` with one row per condition, level and run.
"""

from __future__ import annotations

import argparse
import csv
import json
import tempfile
from pathlib import Path

import cv2

from src.data.dataset import list_frames, list_videos
from src.evaluate import evaluate_checkpoint
from src.ext.robustness import perturb_frame

GRID: tuple[tuple[str, float], ...] = (
    ("noise", 0.02), ("noise", 0.05), ("noise", 0.10),
    ("brightness", 0.6), ("brightness", 0.8), ("brightness", 1.2), ("brightness", 1.5),
    ("blur", 3), ("blur", 5), ("blur", 9),
    ("jpeg", 70), ("jpeg", 40), ("jpeg", 20),
)
FIELDS = ("condition", "level", "run", "auc", "auc_psnr_only", "auc_dist_only", "macro_auc", "scored_frames")


def _row(kind: str, level: float | str, run: str, metrics: dict) -> dict:
    return {"condition": kind, "level": level, "run": run, "auc": metrics["auc"],
            "auc_psnr_only": metrics["auc_psnr_only"], "auc_dist_only": metrics["auc_dist_only"],
            "macro_auc": metrics["macro_auc"], "scored_frames": metrics["scored_frames"]}


def _write_perturbed(source: Path, destination: Path, kind: str, level: float) -> None:
    for video_index, video in enumerate(list_videos(source)):
        out_video = destination / video
        out_video.mkdir(parents=True)
        for frame_index, frame_path in enumerate(list_frames(source / video)):
            bgr = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
            if bgr is None:
                raise OSError(f"Could not read {frame_path}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            changed = perturb_frame(rgb, kind, level, 2020 + video_index * 10000 + frame_index)
            save_path = out_video / f"{frame_path.stem}.png"
            if not cv2.imwrite(str(save_path), cv2.cvtColor(changed, cv2.COLOR_RGB2BGR)):
                raise OSError(f"Could not write {save_path}")


def run(checkpoints: list[Path], dataset_root: Path, labels: Path, output: Path) -> Path:
    source = dataset_root / "ped2" / "testing" / "frames"
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for checkpoint in checkpoints:
        clean = Path("results") / checkpoint.parent.name / "metrics.json"
        if clean.is_file():
            rows.append(_row("clean", "", checkpoint.parent.name, json.loads(clean.read_text(encoding="utf-8"))))
    for kind, level in GRID:
        pending = [c for c in checkpoints
                   if not (output / "E4_runs" / f"{kind}_{level:g}" / c.parent.name / "metrics.json").is_file()]
        if pending:
            with tempfile.TemporaryDirectory(prefix="mnad_robust_", dir=output) as temp:
                root = Path(temp)
                _write_perturbed(source, root / "ped2" / "testing" / "frames", kind, level)
                for checkpoint in pending:
                    evaluate_checkpoint(checkpoint, root, labels,
                                        output_dir=output / "E4_runs" / f"{kind}_{level:g}" / checkpoint.parent.name)
        for checkpoint in checkpoints:
            path = output / "E4_runs" / f"{kind}_{level:g}" / checkpoint.parent.name / "metrics.json"
            rows.append(_row(kind, f"{level:g}", checkpoint.parent.name, json.loads(path.read_text(encoding="utf-8"))))
        print(f"{kind} {level:g}: " + ", ".join(f"{r['run']} {100 * r['auc']:.2f}" for r in rows[-len(checkpoints):]))
    csv_path = output / "E4.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return csv_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoints", nargs="+", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, default=Path("dataset"))
    parser.add_argument("--labels", type=Path, default=Path("data/frame_labels_ped2.npy"))
    parser.add_argument("--output", type=Path, default=Path("results/ablations"))
    args = parser.parse_args()
    print(run(args.checkpoints, args.dataset_root, args.labels, args.output))


if __name__ == "__main__":
    main()
