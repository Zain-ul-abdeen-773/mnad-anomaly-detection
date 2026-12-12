"""Measure causal alert metrics for Ped2 using training-only calibration."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from scripts.run_on_video import process_video
from src.data.dataset import list_frames, list_videos
from src.ext.adaptive_threshold import alert_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, default=Path("dataset"))
    parser.add_argument("--labels", type=Path, default=Path("data/frame_labels_ped2.npy"))
    parser.add_argument("--output", type=Path, default=Path("results/alert_metrics_ped2.json"))
    parser.add_argument("--percentile", type=float, default=99.5)
    parser.add_argument("--persistence", type=float, default=0.5)
    args = parser.parse_args()
    test_root = args.dataset_root / "ped2" / "testing" / "frames"
    videos = list_videos(test_root)
    lengths = [len(list_frames(test_root / video)) for video in videos]
    labels = np.load(args.labels).reshape(-1)
    if len(labels) != sum(lengths):
        raise ValueError("Ped2 labels and test frame counts do not align.")
    fps = 15.0  # directory input uses the project pipeline's documented 15 fps assumption
    rows = []
    offset = 0
    for video, length in zip(videos, lengths):
        output_dir = args.output.parent / "alert_video_runs" / video
        result = process_video(
            test_root / video,
            args.checkpoint,
            args.calibration,
            args.percentile,
            args.persistence,
            output_dir=output_dir,
        )
        local_labels = labels[offset:offset + length]
        intervals = [(int(row["start_frame"]), int(row["raised_at_frame"]),
                      int(row["end_frame"])) for row in result["alerts"]]
        metrics = alert_metrics(intervals, local_labels, fps)
        rows.append({"video": video, "alert_count": len(intervals),
                     "threshold": result["threshold"], **metrics})
        offset += length
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump({"threshold_percentile": args.percentile,
                   "persistence_seconds": args.persistence,
                   "fps_assumption": fps,
                   "calibration_source": "normal training split",
                   "videos": rows,
                   "total_false_alarms": sum(row["false_alarms"] for row in rows),
                   "total_events": sum(row["events"] for row in rows),
                   "total_events_detected": sum(row["events_detected"] for row in rows),
                   "total_normal_hours": sum(row["normal_hours"] for row in rows),
                   "aggregate_false_alarms_per_hour": (
                       sum(row["false_alarms"] for row in rows) /
                       sum(row["normal_hours"] for row in rows)
                       if sum(row["normal_hours"] for row in rows) > 0 else 0.0
                   ),
                   "aggregate_event_recall": (
                       sum(row["events_detected"] for row in rows) /
                       sum(row["events"] for row in rows)
                       if sum(row["events"] for row in rows) else 0.0
                   )}, handle, indent=2)
    csv_path = args.output.with_suffix(".csv")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(args.output, csv_path)


if __name__ == "__main__":
    main()
