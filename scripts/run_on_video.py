"""Causal video scoring, alerts, localization and crop export."""

from __future__ import annotations

import argparse
import json
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any, Callable, Iterator

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from src.data.dataset import list_frames
from src.eval.scores import psnr_from_mse, regular_score
from src.ext.local_score import local_psnr, topk_mean
from src.ext.localize import crop_from_box, localize
from src.ext.online_score import ScoreCalibration
from src.models.mnad import MNAD
from src.utils.io import load_checkpoint
from src.viz.overlays import draw_box
from src.viz.style import INK_2, MEMORY, NO_MEMORY, apply_style


def _source_info(source: str | Path, frame_fps: float = 15.0) -> tuple[float, tuple[int, int], int | None]:
    """Return source FPS, frame shape, and frame count when available.

    A folder of frames has no frame rate of its own: it is taken as ``frame_fps`` (Ped2: 15).
    """
    path = Path(source)
    if path.is_dir():
        frames = list_frames(path)
        if not frames:
            raise ValueError(f"No image frames found in {path}")
        first = cv2.imread(str(frames[0]), cv2.IMREAD_COLOR)
        if first is None:
            raise OSError(f"Could not read frame {frames[0]}")
        return frame_fps, first.shape[:2], len(frames)
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise OSError(f"Could not open video {path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    if not np.isfinite(fps) or fps <= 0 or width <= 0 or height <= 0:
        raise ValueError(f"Video has invalid metadata: fps={fps}, size={width}x{height}")
    return fps, (height, width), count if count > 0 else None


def _iter_frames(source: str | Path) -> Iterator[np.ndarray]:
    """Yield source frames one at a time to keep video memory bounded."""
    path = Path(source)
    if path.is_dir():
        for frame_path in list_frames(path):
            frame = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
            if frame is None:
                raise OSError(f"Could not read frame {frame_path}")
            yield frame
        return
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise OSError(f"Could not open video {path}")
    try:
        while True:
            success, frame = capture.read()
            if not success:
                break
            yield frame
    finally:
        capture.release()


def _to_tensor(frame_bgr: np.ndarray, size: int, device: torch.device) -> torch.Tensor:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR)
    values = resized.astype(np.float32) / 127.5 - 1.0
    return torch.from_numpy(values).permute(2, 0, 1).unsqueeze(0).to(device)


def _load_calibration(path: str | Path) -> tuple[ScoreCalibration, dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    required = ("psnr_low", "psnr_high", "distance_low", "distance_high")
    missing = [key for key in required if key not in payload]
    if missing:
        raise ValueError(f"Calibration is missing: {', '.join(missing)}")
    calibration = ScoreCalibration(
        psnr_low=float(payload["psnr_low"]),
        psnr_high=float(payload["psnr_high"]),
        distance_low=float(payload["distance_low"]),
        distance_high=float(payload["distance_high"]),
        score_lambda=float(payload.get("score_lambda", 0.6)),
    )
    return calibration, payload


def _calibrated_threshold(
    payload: dict[str, Any], percentile: float, local_mode: bool
) -> float:
    source = payload
    if local_mode:
        local_values = payload.get("local_calibration")
        if not isinstance(local_values, dict):
            raise ValueError("Local threshold calibration is not available.")
        source = local_values
    thresholds = source.get("score_percentiles")
    if isinstance(thresholds, dict):
        exact = str(percentile)
        if exact in thresholds:
            return float(thresholds[exact])
        available = [(float(key), float(value)) for key, value in thresholds.items()]
        if available:
            return min(available, key=lambda pair: abs(pair[0] - percentile))[1]
    if source.get("threshold") is not None:
        return float(source["threshold"])
    raise ValueError(
        "Calibration JSON needs score_percentiles or threshold computed from "
        "normal-only footage."
    )


def _write_alert(
    alert_id: int,
    start_score_index: int,
    raised_score_index: int,
    end_score_index: int,
    frame_offset: int,
    peak: tuple[float, int, np.ndarray, np.ndarray],
    crop_root: Path,
) -> dict[str, Any]:
    score, score_index, frame, error_map = peak
    localization = localize(error_map, frame.shape[:2])
    box = localization["box"]
    if not isinstance(box, tuple):
        raise RuntimeError("Localization returned an invalid bounding box.")
    crop_path = crop_root / f"alert_{alert_id:03d}.jpg"
    if not cv2.imwrite(str(crop_path), crop_from_box(frame, box)):
        raise OSError(f"Could not save alert crop {crop_path}")
    return {
        "alert_id": alert_id,
        "start_frame": start_score_index + frame_offset,
        "raised_at_frame": raised_score_index + frame_offset,
        "end_frame": end_score_index + frame_offset,
        "peak_frame": score_index + frame_offset,
        "score": float(score),
        "box": list(box),
        "confident": bool(localization["confident"]),
        "crop": str(crop_path),
    }


def _score_strip(
    scores: list[float],
    current_index: int,
    threshold: float,
    width: int,
    panel_height: int = 60,
) -> np.ndarray:
    """Render a compact causal score history and calibrated threshold line."""
    panel = np.zeros((panel_height, width, 3), dtype=np.uint8)
    if not scores:
        return panel
    visible = np.asarray(scores[max(0, current_index - width + 1) : current_index + 1])
    if visible.size == 0:
        return panel
    x_values = np.linspace(0, width - 1, num=visible.size, dtype=np.int32)
    y_values = np.clip(
        panel_height - 7 - visible * (panel_height - 14), 0, panel_height - 1
    ).astype(np.int32)
    points = np.column_stack((x_values, y_values)).reshape(-1, 1, 2)
    if len(points) > 1:
        cv2.polylines(panel, [points], False, (0, 220, 0), 1, cv2.LINE_AA)
    threshold_y = int(
        np.clip(
            panel_height - 7 - threshold * (panel_height - 14),
            0,
            panel_height - 1,
        )
    )
    cv2.line(panel, (0, threshold_y), (width - 1, threshold_y), (0, 0, 255), 1)
    cv2.putText(
        panel,
        f"score {scores[current_index]:.3f} | threshold {threshold:.3f}",
        (6, 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.4,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return panel


def _open_writer(path: Path, fps: float, size: tuple[int, int]) -> cv2.VideoWriter:
    """Open an MP4 writer, preferring H.264 (plays in browsers) over MPEG-4 Part 2."""
    for codec in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, size)
        if writer.isOpened():
            return writer
        writer.release()
    raise OSError(f"Could not create annotated video {path} with H.264 or MPEG-4.")


def _save_score_curve(
    path: Path,
    frame_indices: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    alerts: list[dict[str, Any]],
) -> None:
    """Plot the causal score against the calibrated threshold (report style)."""
    apply_style()
    figure, axis = plt.subplots(figsize=(11, 3.2))
    for row in alerts:
        axis.axvspan(row["start_frame"], row["end_frame"], color=NO_MEMORY, alpha=0.14, linewidth=0)
    axis.plot(frame_indices, scores, color=MEMORY, linewidth=1.8, label="Causal EMA anomaly score")
    axis.axhline(threshold, color=INK_2, linestyle=(0, (5, 3)), linewidth=1.3,
                 label=f"Normal-calibrated threshold ({threshold:.3f})")
    if alerts:
        axis.plot([], [], color=NO_MEMORY, alpha=0.35, linewidth=8, label=f"Alert interval ({len(alerts)})")
    axis.set_xlabel("Frame index")
    axis.set_ylabel("Calibrated score")
    axis.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, fontsize=8, frameon=False)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


@torch.no_grad()
def process_video(
    source: str | Path,
    checkpoint_path: str | Path,
    calibration_path: str | Path,
    threshold_percentile: float = 99.5,
    persistence_seconds: float = 0.5,
    local_mode: bool = False,
    output_dir: str | Path = "demo/outputs",
    frame_fps: float = 15.0,
    progress: Callable[[str, int, int | None], None] | None = None,
) -> dict[str, Any]:
    """Score and annotate a video in two bounded-memory passes.

    ``frame_fps`` is the frame rate of a folder of frames (a video file carries its own).
    ``progress(stage, done, total)`` is called once per frame of each pass, if given.
    """
    if persistence_seconds <= 0:
        raise ValueError("persistence_seconds must be positive.")
    if not 0.0 <= threshold_percentile <= 100.0:
        raise ValueError("threshold_percentile must be in [0,100].")
    fps, (height, width), total = _source_info(source, frame_fps)
    calibration, payload = _load_calibration(calibration_path)
    threshold = _calibrated_threshold(payload, threshold_percentile, local_mode)
    local_values = payload.get("local_calibration") if local_mode else None
    if local_mode and not isinstance(local_values, dict):
        raise ValueError("Local demo scoring requires local_calibration bounds.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = load_checkpoint(checkpoint_path, device)
    config = checkpoint["config"]
    model = MNAD.from_config(config).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    output_root = Path(output_dir) / uuid.uuid4().hex
    crop_root = output_root / "crops"
    crop_root.mkdir(parents=True, exist_ok=True)
    window_length = 4 if model.variant == "pred" else 1
    frame_offset = 4 if model.variant == "pred" else 0
    required_run = max(1, round(persistence_seconds * fps))
    release_threshold = 0.8 * threshold
    history: deque[torch.Tensor] = deque(maxlen=window_length)
    recent: deque[tuple[float, int, np.ndarray, np.ndarray]] = deque(
        maxlen=required_run
    )
    scores: list[float] = []
    alerts: list[dict[str, Any]] = []
    frame_count = 0
    run_length = 0
    active = False
    active_start = 0
    raised_at = 0
    last_end = -required_run - 1
    candidate: tuple[float, int, np.ndarray, np.ndarray] | None = None
    previous_ema: float | None = None
    started = time.perf_counter()

    for frame_index, frame in enumerate(_iter_frames(source)):
        frame_count += 1
        if progress is not None:
            progress("scoring", frame_count, total)
        current = _to_tensor(frame, int(config["img_size"]), device)
        if model.variant == "pred":
            if len(history) < window_length:
                history.append(current)
                continue
            inputs = torch.cat(list(history), dim=1)
            target = current
            history.append(current)
        else:
            inputs, target = current, current

        result = model(inputs, update_memory=False)
        output = result["out"]
        mse = F.mse_loss((output + 1.0) / 2.0, (target + 1.0) / 2.0)
        psnr = float(psnr_from_mse(float(mse)))
        distance = float(result["dist"].item()) if result["dist"] is not None else None
        active_calibration = calibration
        if local_mode:
            psnr = local_psnr(output, target)
            if distance is not None:
                distance = topk_mean(
                    result["dist_map"], float(local_values.get("topk_fraction", 0.1))
                )
            active_calibration = ScoreCalibration(
                psnr_low=float(local_values["psnr_low"]),
                psnr_high=float(local_values["psnr_high"]),
                distance_low=float(local_values.get("distance_low", 0.0)),
                distance_high=float(local_values.get("distance_high", 1.0)),
                score_lambda=calibration.score_lambda,
            )
        raw_score = active_calibration.score(psnr, distance)
        score = (
            raw_score
            if previous_ema is None
            else 0.3 * raw_score + 0.7 * previous_ema
        )
        previous_ema = score
        score_index = len(scores)
        scores.append(score)
        error_map = (
            (((output + 1.0) / 2.0) - ((target + 1.0) / 2.0))
            .pow(2)
            .mean(dim=1)[0]
            .cpu()
            .numpy()
        )
        recent.append((score, score_index, frame.copy(), error_map))

        if (
            model.use_memory
            and model.memory is not None
            and regular_score(output, target) <= float(config.get("gamma", 0.01))
        ):
            queries = result["qf"]
            if queries is None:
                raise RuntimeError("Model did not return queries for the memory update.")
            model.memory.commit(queries)

        if not active:
            run_length = run_length + 1 if score >= threshold else 0
            if run_length >= required_run and score_index - last_end > 0:
                active = True
                active_start = score_index - required_run + 1
                raised_at = score_index
                candidate = max(recent, key=lambda item: item[0])
        elif score < release_threshold:
            if candidate is None:
                raise RuntimeError("An active alert has no localization candidate.")
            alerts.append(
                _write_alert(
                    len(alerts) + 1,
                    active_start,
                    raised_at,
                    score_index - 1,
                    frame_offset,
                    candidate,
                    crop_root,
                )
            )
            active = False
            run_length = 0
            last_end = score_index - 1
            candidate = None
        elif candidate is None or score > candidate[0]:
            candidate = (score, score_index, frame.copy(), error_map)

    if active:
        if candidate is None:
            raise RuntimeError("An active alert has no localization candidate.")
        alerts.append(
            _write_alert(
                len(alerts) + 1,
                active_start,
                raised_at,
                len(scores) - 1,
                frame_offset,
                candidate,
                crop_root,
            )
        )
    if not scores:
        raise ValueError(
            f"Source needs at least {frame_offset + 1} frames for {model.variant} scoring."
        )

    alert_boxes = [
        (row["start_frame"], row["end_frame"], tuple(row["box"]))
        for row in alerts
    ]
    annotated_path = output_root / "annotated.mp4"
    writer = _open_writer(annotated_path, fps, (width, height + 60))
    try:
        rendered = 0
        for frame_index, frame in enumerate(_iter_frames(source)):
            active_box = next(
                (
                    box
                    for start, end, box in alert_boxes
                    if start <= frame_index <= end
                ),
                None,
            )
            if active_box is not None:
                score_index = frame_index - frame_offset
                frame = draw_box(
                    frame,
                    active_box,
                    label=f"ALERT {scores[score_index]:.3f}",
                )
            score_index = frame_index - frame_offset
            panel = _score_strip(
                scores,
                score_index,
                threshold,
                width,
            ) if 0 <= score_index < len(scores) else np.zeros(
                (60, width, 3), dtype=np.uint8
            )
            writer.write(np.vstack((frame, panel)))
            rendered += 1
            if progress is not None:
                progress("rendering", rendered, frame_count)
        if rendered != frame_count:
            raise OSError(
                f"Second pass decoded {rendered} frames; first pass decoded {frame_count}."
            )
    finally:
        writer.release()

    curve_path = output_root / "score_curve.png"
    _save_score_curve(curve_path, np.arange(frame_offset, frame_offset + len(scores)),
                      np.asarray(scores), threshold, alerts)
    alerts_path = output_root / "alerts.jsonl"
    with alerts_path.open("w", encoding="utf-8") as handle:
        for row in alerts:
            handle.write(json.dumps(row) + "\n")
    elapsed = time.perf_counter() - started
    return {
        "annotated_video": str(annotated_path),
        "score_curve": str(curve_path),
        "alerts_path": str(alerts_path),
        "crop_paths": [row["crop"] for row in alerts],
        "alerts": alerts,
        "fps": frame_count / elapsed if elapsed > 0 else None,
        "alert_count": len(alerts),
        "threshold": threshold,
        "scores": [float(s) for s in scores],          # causal EMA score of frame frame_offset + i
        "frame_offset": frame_offset,
        "frames": frame_count,
        "source_fps": fps,
        "persistence_frames": required_run,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", required=True, help="Video file or directory of ordered frames."
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--calibration", required=True)
    parser.add_argument("--threshold-percentile", type=float, default=99.5)
    parser.add_argument("--persistence-seconds", type=float, default=0.5)
    parser.add_argument("--local-score", action="store_true")
    parser.add_argument("--output-dir", default="demo/outputs")
    args = parser.parse_args()
    result = process_video(
        args.source,
        args.checkpoint,
        args.calibration,
        args.threshold_percentile,
        args.persistence_seconds,
        args.local_score,
        args.output_dir,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
