"""Reproducible exploratory data analysis for frame-based video datasets.

The analysis samples frames deterministically to keep memory bounded. All
tables and figures are computed from the supplied dataset and are not
pre-populated with benchmark or paper results.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data.dataset import list_frames, list_videos

_FIGURE_NAMES = (
    "01_frames_per_video.png",
    "02_abnormal_prevalence.png",
    "03_label_timeline.png",
    "04_event_durations.png",
    "05_rgb_mean_distributions.png",
    "06_brightness_trajectories.png",
    "07_optical_flow_magnitude.png",
    "08_sampled_frames.png",
    "09_luminance_by_video.png",
    "10_luminance_by_label.png",
    "11_motion_by_label.png",
    "12_source_resolutions.png",
)


def _read_rgb(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(f"Could not decode image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _sample_indices(
    length: int, maximum: int, rng: np.random.Generator
) -> np.ndarray:
    if length <= 0:
        return np.empty(0, dtype=np.int64)
    if length <= maximum:
        return np.arange(length, dtype=np.int64)
    if maximum == 2:
        return np.asarray([0, length - 1], dtype=np.int64)
    interior = rng.choice(np.arange(1, length - 1), size=maximum - 2, replace=False)
    return np.sort(np.concatenate(([0, length - 1], interior))).astype(np.int64)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _segments(labels: np.ndarray) -> list[tuple[int, int, int]]:
    values = np.asarray(labels, dtype=np.uint8).reshape(-1)
    if values.size == 0:
        return []
    result = []
    start = 0
    for index in range(1, len(values) + 1):
        if index == len(values) or values[index] != values[start]:
            result.append((start, index - 1, int(values[start])))
            start = index
    return result


def _plot_frame_counts(video_rows: list[dict[str, Any]], output: Path) -> None:
    names = [f"{row['split']}/{row['video']}" for row in video_rows]
    counts = [row["frames"] for row in video_rows]
    colors = ["#4472C4" if row["split"] == "training" else "#70AD47" for row in video_rows]
    figure, axis = plt.subplots(figsize=(max(10, len(names) * 0.35), 5))
    axis.bar(names, counts, color=colors)
    axis.set_xlabel("Video (split/name)")
    axis.set_ylabel("Frame count (frames/video)")
    axis.set_title("Frames per video")
    axis.tick_params(axis="x", labelrotation=90)
    figure.tight_layout()
    figure.savefig(output, dpi=150)
    plt.close(figure)


def _plot_label_prevalence(video_rows: list[dict[str, Any]], output: Path) -> None:
    rows = [row for row in video_rows if row["split"] == "testing" and row["abnormal_frames"] is not None]
    if not rows:
        return
    names = [row["video"] for row in rows]
    ratios = [100.0 * row["abnormal_frames"] / row["frames"] for row in rows]
    figure, axis = plt.subplots(figsize=(max(9, len(names) * 0.4), 5))
    axis.bar(names, ratios, color="#C0504D")
    axis.set_xlabel("Test video")
    axis.set_ylabel("Abnormal frames (%)")
    axis.set_title("Abnormal-label prevalence by test video")
    axis.tick_params(axis="x", labelrotation=90)
    figure.tight_layout()
    figure.savefig(output, dpi=150)
    plt.close(figure)


def _plot_label_timelines(
    labels_by_video: dict[str, np.ndarray], output: Path
) -> None:
    if not labels_by_video:
        return
    figure, axis = plt.subplots(figsize=(12, max(4, len(labels_by_video) * 0.35)))
    for row, labels in enumerate(labels_by_video.values()):
        abnormal = np.flatnonzero(labels)
        axis.scatter(abnormal, np.full(abnormal.shape, row), s=2, marker="|", color="#C0504D")
    axis.set_yticks(range(len(labels_by_video)), list(labels_by_video))
    axis.set_xlabel("Frame index within video (frames)")
    axis.set_ylabel("Test video")
    axis.set_title("Frame-level ground-truth abnormal intervals")
    axis.grid(axis="x", alpha=0.2)
    figure.tight_layout()
    figure.savefig(output, dpi=150)
    plt.close(figure)


def _plot_event_durations(event_rows: list[dict[str, Any]], output: Path) -> None:
    durations = [row["duration_frames"] for row in event_rows]
    if not durations:
        return
    figure, axis = plt.subplots(figsize=(8, 4))
    axis.hist(durations, bins=min(30, max(5, int(np.sqrt(len(durations))))), color="#8064A2")
    axis.set_xlabel("Abnormal event duration (frames)")
    axis.set_ylabel("Event count (events)")
    axis.set_title("Ground-truth abnormal event duration distribution")
    figure.tight_layout()
    figure.savefig(output, dpi=150)
    plt.close(figure)


def _plot_rgb_histogram(sample_stats: list[dict[str, Any]], output: Path) -> None:
    if not sample_stats:
        return
    figure, axis = plt.subplots(figsize=(9, 5))
    colors = ("red", "green", "blue")
    for channel, color in enumerate(colors):
        axis.hist(
            [row[f"channel_mean_{channel}"] for row in sample_stats],
            bins=40,
            alpha=0.45,
            color=color,
            label=f"{color.title()} mean intensity",
        )
    axis.set_xlabel("Mean pixel intensity (0-255 scale)")
    axis.set_ylabel("Sampled frames (count)")
    axis.set_title("Per-frame RGB mean intensity distributions")
    axis.legend()
    figure.tight_layout()
    figure.savefig(output, dpi=150)
    plt.close(figure)


def _plot_video_brightness(video_brightness: dict[str, list[float]], output: Path) -> None:
    if not video_brightness:
        return
    figure, axis = plt.subplots(figsize=(12, 5))
    for video, values in video_brightness.items():
        axis.plot(np.linspace(0, 100, len(values)), values, alpha=0.7, label=video)
    axis.set_xlabel("Relative video progress (%)")
    axis.set_ylabel("Mean luminance (0-255 scale)")
    axis.set_title("Brightness trajectory for sampled videos")
    if len(video_brightness) <= 12:
        axis.legend(ncol=2, fontsize=8)
    figure.tight_layout()
    figure.savefig(output, dpi=150)
    plt.close(figure)


def _boxplot_with_labels(
    axis: Any, values: list[list[float]], labels: list[str]
) -> None:
    axis.boxplot(values, showfliers=False)
    positions = np.arange(1, len(labels) + 1)
    axis.set_xticks(positions)
    axis.set_xticklabels(labels)


def _plot_flow(flow_rows: list[dict[str, Any]], output: Path) -> None:
    if not flow_rows:
        return
    figure, axis = plt.subplots(figsize=(8, 4))
    training = [row["mean_flow_px"] for row in flow_rows if row["split"] == "training"]
    testing = [row["mean_flow_px"] for row in flow_rows if row["split"] == "testing"]
    values = [value for value in (training, testing) if value]
    labels = [label for label, value in zip(("Training", "Testing"), (training, testing)) if value]
    _boxplot_with_labels(axis, values, labels)
    axis.set_xlabel("Dataset split")
    axis.set_ylabel("Optical-flow magnitude (pixels/sample interval)")
    axis.set_title("Sampled motion magnitude by split")
    figure.tight_layout()
    figure.savefig(output, dpi=150)
    plt.close(figure)


def _plot_frame_montage(
    selected_frames: list[tuple[str, str, int, np.ndarray]], output: Path
) -> None:
    if not selected_frames:
        return
    columns = min(4, len(selected_frames))
    rows = int(np.ceil(len(selected_frames) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(4 * columns, 3 * rows), squeeze=False)
    for axis, (split, video, frame_index, image) in zip(axes.flat, selected_frames):
        axis.imshow(image)
        axis.set_title(f"{split}/{video} frame {frame_index}")
        axis.axis("off")
    for axis in list(axes.flat)[len(selected_frames) :]:
        axis.axis("off")
    figure.suptitle("Deterministic frame sample (visual quality check)")
    figure.tight_layout()
    figure.savefig(output, dpi=150)
    plt.close(figure)


def run_eda(
    dataset_root: str | Path,
    dataset_name: str,
    labels_path: str | Path | None = None,
    output_root: str | Path = "reports/generated/eda",
    max_frames_per_video: int = 120,
    seed: int = 2020,
) -> dict[str, Any]:
    """Analyze the available dataset and write reproducible CSV/JSON/PNG outputs."""
    if max_frames_per_video < 2:
        raise ValueError("max_frames_per_video must be at least 2 for motion analysis.")
    root = Path(dataset_root) / dataset_name
    output = Path(output_root) / dataset_name
    output.mkdir(parents=True, exist_ok=True)
    for figure_name in _FIGURE_NAMES:
        (output / figure_name).unlink(missing_ok=True)
    rng = np.random.default_rng(seed)
    supplied_labels = Path(labels_path) if labels_path is not None else None
    if supplied_labels is None:
        candidate = Path("data") / f"frame_labels_{dataset_name}.npy"
        supplied_labels = candidate if candidate.is_file() else None
    all_test_frame_count = sum(
        len(list_frames(root / "testing" / "frames" / video))
        for video in list_videos(root / "testing" / "frames")
    )
    labels = (
        np.load(supplied_labels, allow_pickle=False).reshape(-1)
        if supplied_labels is not None
        else None
    )
    if labels is not None and len(labels) != all_test_frame_count:
        raise ValueError(
            f"Label/frame count mismatch: {len(labels)} labels for "
            f"{all_test_frame_count} test frames."
        )
    if labels is not None and not np.isin(labels, (0, 1)).all():
        raise ValueError("Labels must contain only zero and one.")

    video_rows: list[dict[str, Any]] = []
    event_rows: list[dict[str, Any]] = []
    frame_stats: list[dict[str, Any]] = []
    flow_rows: list[dict[str, Any]] = []
    selected_frames: list[tuple[str, str, int, np.ndarray]] = []
    selected_category_counts: dict[tuple[str, str], int] = {}
    video_brightness: dict[str, list[float]] = {}
    labels_by_video: dict[str, np.ndarray] = {}
    global_label_offset = 0
    sample_limit = max_frames_per_video
    for split in ("training", "testing"):
        split_root = root / split / "frames"
        videos = list_videos(split_root)
        if not videos:
            raise FileNotFoundError(f"No {split} videos found under {split_root}")
        for video_name in videos:
            frame_paths = list_frames(split_root / video_name)
            if not frame_paths:
                raise ValueError(f"No frames found in {split_root / video_name}")
            indices = _sample_indices(len(frame_paths), sample_limit, rng)
            video_labels = None
            if split == "testing" and labels is not None:
                start = global_label_offset
                video_labels = labels[start : start + len(frame_paths)]
                global_label_offset += len(frame_paths)
                labels_by_video[video_name] = video_labels
                abnormal_indices = np.flatnonzero(video_labels)
                if abnormal_indices.size and not np.isin(abnormal_indices, indices).any():
                    indices[-2] = int(abnormal_indices[0])
                    indices = np.unique(indices)
            abnormal_count = (
                int(video_labels.sum()) if video_labels is not None else None
            )
            video_rows.append(
                {
                    "split": split,
                    "video": video_name,
                    "frames": len(frame_paths),
                    "sampled_frames": len(indices),
                    "height": None,
                    "width": None,
                    "channels": 3,
                    "abnormal_frames": abnormal_count,
                    "abnormal_fraction": (
                        abnormal_count / len(frame_paths)
                        if abnormal_count is not None
                        else None
                    ),
                }
            )
            sampled_gray: list[np.ndarray] = []
            sampled_positions: list[int] = []
            brightness: list[float] = []
            video_frame_stats = []
            for index in indices:
                image = _read_rgb(frame_paths[int(index)])
                height, width = image.shape[:2]
                row = video_rows[-1]
                if row["height"] is None:
                    row["height"], row["width"] = height, width
                elif row["height"] != height or row["width"] != width:
                    row["height"] = "variable"
                    row["width"] = "variable"
                resized = cv2.resize(image, (64, 64), interpolation=cv2.INTER_AREA)
                channel_means = resized.reshape(-1, 3).mean(axis=0)
                luminance = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
                mean_brightness = float(luminance.mean())
                abnormal = (
                    bool(video_labels[int(index)])
                    if video_labels is not None
                    else None
                )
                stat = {
                    "split": split,
                    "video": video_name,
                    "frame_index": int(index),
                    "abnormal": abnormal,
                    "height": height,
                    "width": width,
                    "channel_mean_0": float(channel_means[0]),
                    "channel_mean_1": float(channel_means[1]),
                    "channel_mean_2": float(channel_means[2]),
                    "luminance_mean": mean_brightness,
                    "luminance_std": float(luminance.std()),
                }
                frame_stats.append(stat)
                video_frame_stats.append(stat)
                brightness.append(mean_brightness)
                sampled_positions.append(int(index))
                sampled_gray.append(
                    cv2.resize(luminance, (128, 128), interpolation=cv2.INTER_AREA)
                )
                is_abnormal = abnormal is True
                category = (
                    (split, "normal" if not is_abnormal else "abnormal")
                    if split == "testing" and video_labels is not None
                    else (split, "sample")
                )
                category_limit = {
                    ("training", "sample"): 4,
                    ("testing", "normal"): 4,
                    ("testing", "abnormal"): 8,
                }.get(category, 0)
                category_count = selected_category_counts.get(category, 0)
                if category_count < category_limit:
                    selected_frames.append(
                        (split, video_name, int(index), resized)
                    )
                    selected_category_counts[category] = category_count + 1
            video_brightness[f"{split}/{video_name}"] = brightness
            if video_labels is not None:
                for start, end, value in _segments(video_labels):
                    if value == 1:
                        event_rows.append(
                            {
                                "video": video_name,
                                "start_frame": start,
                                "end_frame": end,
                                "duration_frames": end - start + 1,
                            }
                        )
            for sample_index in range(1, len(sampled_gray)):
                previous = sampled_gray[sample_index - 1]
                current = sampled_gray[sample_index]
                flow = cv2.calcOpticalFlowFarneback(
                    previous, current, None, 0.5, 3, 15, 3, 5, 1.2, 0
                )
                magnitude = cv2.magnitude(flow[..., 0], flow[..., 1])
                midpoint = (
                    sampled_positions[sample_index - 1]
                    + sampled_positions[sample_index]
                ) // 2
                abnormal = (
                    bool(video_labels[midpoint])
                    if video_labels is not None and split == "testing"
                    else None
                )
                flow_rows.append(
                    {
                        "split": split,
                        "video": video_name,
                        "frame_index": midpoint,
                        "abnormal": abnormal,
                        "mean_flow_px": float(magnitude.mean()),
                        "p95_flow_px": float(np.percentile(magnitude, 95)),
                    }
                )

    _write_csv(output / "video_summary.csv", video_rows)
    _write_csv(output / "frame_sample_stats.csv", frame_stats)
    _write_csv(output / "abnormal_events.csv", event_rows)
    _write_csv(output / "sampled_motion.csv", flow_rows)
    _plot_frame_counts(video_rows, output / "01_frames_per_video.png")
    _plot_label_prevalence(video_rows, output / "02_abnormal_prevalence.png")
    _plot_label_timelines(labels_by_video, output / "03_label_timeline.png")
    _plot_event_durations(event_rows, output / "04_event_durations.png")
    _plot_rgb_histogram(frame_stats, output / "05_rgb_mean_distributions.png")
    _plot_video_brightness(video_brightness, output / "06_brightness_trajectories.png")
    _plot_flow(flow_rows, output / "07_optical_flow_magnitude.png")
    _plot_frame_montage(selected_frames, output / "08_sampled_frames.png")
    _plot_luminance_boxes(frame_stats, output / "09_luminance_by_video.png")
    _plot_luminance_label_comparison(
        frame_stats, output / "10_luminance_by_label.png"
    )
    _plot_flow_label_comparison(flow_rows, output / "11_motion_by_label.png")
    _plot_resolutions(video_rows, output / "12_source_resolutions.png")

    label_counts = (
        {
            "normal_frames": int((labels == 0).sum()),
            "abnormal_frames": int((labels == 1).sum()),
            "total_test_frames": int(len(labels)),
        }
        if labels is not None
        else None
    )
    dataset_summary = {
        "dataset": dataset_name,
        "root": str(root),
        "label_source": str(supplied_labels) if supplied_labels is not None else None,
        "seed": seed,
        "max_frames_per_video": max_frames_per_video,
        "train_videos": sum(row["split"] == "training" for row in video_rows),
        "test_videos": sum(row["split"] == "testing" for row in video_rows),
        "train_frames": sum(
            row["frames"] for row in video_rows if row["split"] == "training"
        ),
        "test_frames": sum(
            row["frames"] for row in video_rows if row["split"] == "testing"
        ),
        "label_counts": label_counts,
        "abnormal_event_count": len(event_rows),
        "decoded_sampled_frames": len(frame_stats),
        "sampled_motion_pairs": len(flow_rows),
        "available_graphs": [
            path.name for path in sorted(output.glob("*.png"))
        ],
    }
    (output / "dataset_summary.json").write_text(
        json.dumps(dataset_summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return dataset_summary


def _plot_luminance_boxes(frame_stats: list[dict[str, Any]], output: Path) -> None:
    groups: dict[str, list[float]] = {}
    for row in frame_stats:
        key = f"{row['split']}/{row['video']}"
        groups.setdefault(key, []).append(row["luminance_mean"])
    if not groups:
        return
    labels = list(groups)
    figure, axis = plt.subplots(figsize=(max(10, len(labels) * 0.35), 5))
    _boxplot_with_labels(axis, [groups[label] for label in labels], labels)
    axis.set_xlabel("Video (split/name)")
    axis.set_ylabel("Sampled mean luminance (0-255 scale)")
    axis.set_title("Per-video sampled brightness spread")
    axis.tick_params(axis="x", labelrotation=90)
    figure.tight_layout()
    figure.savefig(output, dpi=150)
    plt.close(figure)


def _plot_luminance_label_comparison(
    frame_stats: list[dict[str, Any]], output: Path
) -> None:
    normal = [
        row["luminance_mean"]
        for row in frame_stats
        if row["split"] == "testing" and row["abnormal"] is False
    ]
    abnormal = [
        row["luminance_mean"]
        for row in frame_stats
        if row["split"] == "testing" and row["abnormal"] is True
    ]
    if not normal or not abnormal:
        return
    figure, axis = plt.subplots(figsize=(7, 4))
    _boxplot_with_labels(axis, [normal, abnormal], ["Normal", "Abnormal"])
    axis.set_xlabel("Ground-truth frame label")
    axis.set_ylabel("Sampled mean luminance (0-255 scale)")
    axis.set_title("Test-frame brightness by label")
    figure.tight_layout()
    figure.savefig(output, dpi=150)
    plt.close(figure)


def _plot_flow_label_comparison(
    flow_rows: list[dict[str, Any]], output: Path
) -> None:
    normal = [
        row["mean_flow_px"]
        for row in flow_rows
        if row["split"] == "testing" and row["abnormal"] is False
    ]
    abnormal = [
        row["mean_flow_px"]
        for row in flow_rows
        if row["split"] == "testing" and row["abnormal"] is True
    ]
    if not normal or not abnormal:
        return
    figure, axis = plt.subplots(figsize=(7, 4))
    _boxplot_with_labels(axis, [normal, abnormal], ["Normal", "Abnormal"])
    axis.set_xlabel("Ground-truth motion-pair label")
    axis.set_ylabel("Optical-flow magnitude (pixels/sample interval)")
    axis.set_title("Sampled motion by abnormal-frame label")
    figure.tight_layout()
    figure.savefig(output, dpi=150)
    plt.close(figure)


def _plot_resolutions(video_rows: list[dict[str, Any]], output: Path) -> None:
    counts: dict[str, int] = {}
    for row in video_rows:
        if isinstance(row["height"], int) and isinstance(row["width"], int):
            resolution = f"{row['width']}x{row['height']}"
        else:
            resolution = "variable"
        counts[resolution] = counts.get(resolution, 0) + 1
    if not counts:
        return
    figure, axis = plt.subplots(figsize=(7, 4))
    axis.bar(list(counts), list(counts.values()), color="#4BACC6")
    axis.set_xlabel("Source-frame resolution (width x height)")
    axis.set_ylabel("Video count (videos)")
    axis.set_title("Resolution profile")
    figure.tight_layout()
    figure.savefig(output, dpi=150)
    plt.close(figure)
