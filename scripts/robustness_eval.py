"""Evaluate specified image corruptions on local Ped2 test videos.

This is a test-set stress analysis, not a training augmentation or deployment
robustness guarantee. Temporary perturbed frames are removed after each run.
"""

from __future__ import annotations

import argparse
import csv
import tempfile
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data.dataset import list_frames, list_videos
from src.evaluate import evaluate_checkpoint
from src.ext.robustness import perturb_frame


CONDITIONS = (("noise", 0.05), ("brightness", 1.25), ("blur", 5), ("jpeg", 30))


def run(checkpoints: list[Path], dataset_root: Path, labels: Path, output: Path) -> None:
    source = dataset_root / "ped2" / "testing" / "frames"
    videos = list_videos(source)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for kind, level in CONDITIONS:
        with tempfile.TemporaryDirectory(prefix="mnad_robust_", dir=output) as temp:
            root = Path(temp)
            destination = root / "ped2" / "testing" / "frames"
            for video_index, video in enumerate(videos):
                out_video = destination / video
                out_video.mkdir(parents=True)
                for frame_index, frame_path in enumerate(list_frames(source / video)):
                    bgr = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
                    if bgr is None:
                        raise OSError(f"Could not read {frame_path}")
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    changed = perturb_frame(rgb, kind, level, 2020 + video_index * 10000 + frame_index)
                    save_path = out_video / frame_path.name
                    if not cv2.imwrite(str(save_path), cv2.cvtColor(changed, cv2.COLOR_RGB2BGR)):
                        raise OSError(f"Could not write {save_path}")
            for checkpoint in checkpoints:
                metrics = evaluate_checkpoint(
                    checkpoint,
                    root,
                    labels,
                    output_dir=output / "E4_runs" / kind / checkpoint.parent.name,
                )
                rows.append({"condition": kind, "level": level,
                             "run": checkpoint.parent.name, "auc": metrics["auc"],
                             "macro_auc": metrics["macro_auc"],
                             "scored_frames": metrics["scored_frames"]})
    csv_path = output / "E4.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    figure, axis = plt.subplots(figsize=(8, 4.5))
    conditions = [f"{kind}\n{level}" for kind, level in CONDITIONS]
    for checkpoint in checkpoints:
        run_name = checkpoint.parent.name
        values = [next(row["auc"] for row in rows
                       if row["condition"] == kind and row["run"] == run_name)
                  for kind, _ in CONDITIONS]
        axis.plot(conditions, values, marker="o", label=run_name)
    axis.set(ylabel="Ped2 frame AUC", ylim=(0, 1),
             title="Test set corruption stress (lower is worse)")
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(output / "E4_auc.png", dpi=160)
    plt.close(figure)
    print(csv_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", nargs="+", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, default=Path("dataset"))
    parser.add_argument("--labels", type=Path, default=Path("data/frame_labels_ped2.npy"))
    parser.add_argument("--output", type=Path, default=Path("results/ablations"))
    args = parser.parse_args()
    run(args.checkpoints, args.dataset_root, args.labels, args.output)


if __name__ == "__main__":
    main()
