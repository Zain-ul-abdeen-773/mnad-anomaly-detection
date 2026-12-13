"""Localisation quality of the alert boxes on UCSD Ped2 (brief Section 11.3 metrics).

Ped2 ships pixel-level ground-truth masks for all 12 test videos
(``dataset/raw/ped2_source/Test0xx_gt``). For the deployed model this script
re-runs the evaluator's forward pass (gated test-time memory update, carried
across videos, exactly as in ``src/evaluate.py``), keeps the prediction-error
map of every frame, and calls the pipeline's own ``localize`` on it. The PSNR of
that pass is checked against the logged ``scores.npz``.

Alert intervals come from the same causal score, EMA, normal-only thresholds
and persistence rule as ``results/analysis/operating_curve.csv``. For every
operating point and two frame sets (every frame inside an alert, and the peak
frame of each alert, which is the frame the pipeline crops), it reports:

* confident-region rate: share of frames whose box is a confident region;
* hit rate: share of frames whose box centre lies inside the ground-truth mask;
* IoU >= 0.3 rate: share of frames whose box overlaps the bounding box of a
  ground-truth region (a connected component of the mask) with IoU >= 0.3;
* mean best IoU, and how many frames were evaluated / had any ground truth.

Frames without any ground-truth pixels (an alert over normal footage) count as
misses. Writes ``results/analysis/localisation_ped2.csv``, a per-frame file for
the default operating point and the 12-alert-frame figure
``report/figures/localisation_alerts.png`` (first six and six lowest-IoU frames
at the default, a fixed rule).

Usage::

    python -m scripts.localisation_eval
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from src.data.dataset import WindowDataset, list_videos  # noqa: E402
from src.eval.scores import psnr_from_mse, regular_score  # noqa: E402
from src.ext.localize import crop_from_box, localize  # noqa: E402
from src.ext.online_score import ScoreCalibration  # noqa: E402
from src.ext.persistence import persistence_alerts, smooth_ema  # noqa: E402
from src.models.mnad import load_model  # noqa: E402
from src.viz.style import apply_style, save  # noqa: E402

SETTINGS = {
    # dataset: (run, checkpoint file, calibration, fps)
    "ped2": ("ped2_pred_mem_e20_s2020", "epoch_20.pt", "calibration_ped2_e20.json", 15.0),
    "avenue": ("avenue_pred_mem_e2_s2020", "best.pt", "calibration_avenue_e2.json", 25.0),
}
DATASET = "ped2"
RUN = "ped2_pred_mem_e20_s2020"
CHECKPOINT = Path("checkpoints") / RUN / "epoch_20.pt"
CALIBRATION = Path("results/calibration_ped2_e20.json")
MASKS = Path("dataset/raw/ped2_source")
AVENUE_MASKS = Path("dataset/raw/ground_truth_demo.zip")
FRAMES = Path("dataset/ped2/testing/frames")
OUT = Path("results/analysis")
FPS, OFFSET, EMA_ALPHA = 15.0, 4, 0.3
_AVENUE_CACHE: dict[str, list[np.ndarray]] = {}


def use(dataset: str) -> None:
    """Point the module at one dataset (Ped2 is the default)."""
    global DATASET, RUN, CHECKPOINT, CALIBRATION, FRAMES, FPS
    run, checkpoint, calibration, fps = SETTINGS[dataset]
    DATASET, RUN, FPS = dataset, run, fps
    CHECKPOINT = Path("checkpoints") / run / checkpoint
    CALIBRATION = Path("results") / calibration
    FRAMES = Path("dataset") / dataset / "testing" / "frames"


def avenue_masks(video: str) -> list[np.ndarray]:
    """CUHK Avenue pixel masks of one test video, from the official ``testing_label_mask/<n>_label.mat``."""
    if video not in _AVENUE_CACHE:
        import io
        import zipfile

        from scipy.io import loadmat
        _AVENUE_CACHE.clear()
        with zipfile.ZipFile(AVENUE_MASKS) as archive:
            raw = archive.read(f"ground_truth_demo/testing_label_mask/{int(video)}_label.mat")
        volume = loadmat(io.BytesIO(raw))["volLabel"]
        _AVENUE_CACHE[video] = [np.asarray(volume[0, i]) for i in range(volume.shape[1])]
    return _AVENUE_CACHE[video]
PERSISTENCE_SECONDS = (0.3, 0.5, 1.0)
DEFAULT = ("99.5", 0.5)
IOU_HIT = 0.3


def box_iou(first: tuple[int, ...], second: tuple[int, ...]) -> float:
    ax1, ay1, ax2, ay2 = first
    bx1, by1, bx2, by2 = second
    inter = max(0, min(ax2, bx2) - max(ax1, bx1)) * max(0, min(ay2, by2) - max(ay1, by1))
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def mask_files(video: str) -> list[Path]:
    """Mask files in frame order; Ped2 names them 001.bmp or frame001.bmp depending on the video."""
    files = list((MASKS / f"Test{int(video):03d}_gt").glob("*.bmp"))
    return sorted(files, key=lambda p: int("".join(c for c in p.stem if c.isdigit())))


def gt_mask(video: str, frame: int, shape: tuple[int, int]) -> np.ndarray:
    if DATASET == "avenue":
        masks = avenue_masks(video)
        if len(masks) != len(list((FRAMES / video).iterdir())):
            raise ValueError(f"video {video}: mask count does not match frame count")
        mask = masks[frame].astype(np.uint8)
        if mask.shape != shape:
            mask = cv2.resize(mask, shape[::-1], interpolation=cv2.INTER_NEAREST)
        return mask > 0
    files = mask_files(video)
    if len(files) != len(list((FRAMES / video).iterdir())):
        raise ValueError(f"video {video}: mask count does not match frame count")
    path = files[frame]
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(path)
    if mask.shape != shape:
        mask = cv2.resize(mask, shape[::-1], interpolation=cv2.INTER_NEAREST)
    return mask > 0


def gt_regions(mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return [(int(x), int(y), int(x + w), int(y + h)) for x, y, w, h, _ in stats[1:count]]


def judge(box: tuple[int, int, int, int], mask: np.ndarray) -> dict[str, Any]:
    regions = gt_regions(mask)
    cx = min(mask.shape[1] - 1, (box[0] + box[2]) // 2)
    cy = min(mask.shape[0] - 1, (box[1] + box[3]) // 2)
    best = max((box_iou(box, region) for region in regions), default=0.0)
    return {"has_gt": bool(regions), "hit": bool(mask[cy, cx]), "iou": best, "iou_hit": best >= IOU_HIT}


@torch.no_grad()
def localise_every_frame(device: torch.device) -> tuple[dict[str, list[dict[str, Any]]], dict[str, np.ndarray]]:
    model, checkpoint = load_model(CHECKPOINT, device)
    model.eval()
    gamma = float(checkpoint["config"].get("gamma", 0.01))
    archive = np.load(Path("results") / RUN / "scores.npz")
    records: dict[str, list[dict[str, Any]]] = {}
    max_psnr_gap = {}
    for video in list_videos(FRAMES):
        dataset = WindowDataset(FRAMES, 5, 256, videos=[video])
        source_shape = cv2.imread(str(sorted((FRAMES / video).iterdir())[0])).shape[:2]
        rows, psnrs = [], []
        for index in range(len(dataset)):
            window = dataset[index].unsqueeze(0).to(device)
            inputs, target = window[:, :12], window[:, 12:]
            output = model(inputs, update_memory=False)
            prediction = output["out"]
            psnrs.append(float(psnr_from_mse(float(F.mse_loss((prediction + 1) / 2, (target + 1) / 2)))))
            error = (((prediction + 1) / 2 - (target + 1) / 2) ** 2).mean(dim=1)[0].cpu().numpy()
            located = localize(error, source_shape)
            frame = index + OFFSET
            box = tuple(int(v) for v in located["box"])
            rows.append({"video": video, "frame": frame, "box": box, "confident": bool(located["confident"]),
                         **judge(box, gt_mask(video, frame, source_shape))})
            if regular_score(prediction, target) <= gamma:
                model.memory.commit(output["qf"])
        records[video] = rows
        max_psnr_gap[video] = np.abs(np.array(psnrs) - archive[f"{video}__psnr"])
    return records, max_psnr_gap


def alert_intervals(percentile: str, seconds: float) -> dict[str, list[tuple[int, int, int, int]]]:
    """Per video: (start, raised, end, peak) in source-frame indices."""
    payload = json.loads(CALIBRATION.read_text(encoding="utf-8"))
    calibration = ScoreCalibration(payload["psnr_low"], payload["psnr_high"], payload["distance_low"],
                                   payload["distance_high"], payload["score_lambda"])
    archive = np.load(Path("results") / RUN / "scores.npz")
    threshold = float(payload["score_percentiles"][percentile])
    k = max(1, round(seconds * FPS))
    result = {}
    for video in list_videos(FRAMES):
        raw = [calibration.score(p, d) for p, d in zip(archive[f"{video}__psnr"], archive[f"{video}__dist"])]
        smooth = smooth_ema(np.array(raw), EMA_ALPHA)
        result[video] = [(a + OFFSET, b + OFFSET, c + OFFSET, int(a + np.argmax(smooth[a:c + 1])) + OFFSET)
                         for a, b, c in persistence_alerts(smooth, threshold, k)]
    return result


def summarise(frames: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(frames)
    if n == 0:
        return {"frames": 0, "frames_with_gt": 0, "confident_rate": "", "hit_rate": "", "iou03_rate": "", "mean_iou": ""}
    return {
        "frames": n,
        "frames_with_gt": sum(f["has_gt"] for f in frames),
        "confident_rate": float(np.mean([f["confident"] for f in frames])),
        "hit_rate": float(np.mean([f["hit"] for f in frames])),
        "iou03_rate": float(np.mean([f["iou_hit"] for f in frames])),
        "mean_iou": float(np.mean([f["iou"] for f in frames])),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def figure(selected: list[tuple[str, dict[str, Any]]]) -> None:
    apply_style()
    fig, axes = plt.subplots(4, 6, figsize=(13, 7.4), gridspec_kw={"height_ratios": [1, 0.8, 1, 0.8]})
    for slot, (group, record) in enumerate(selected):
        row, col = 2 * (slot // 6), slot % 6
        path = sorted((FRAMES / record["video"]).iterdir())[record["frame"]]
        frame = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        mask = gt_mask(record["video"], record["frame"], frame.shape[:2])
        shown = frame.copy()
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(shown, contours, -1, (40, 200, 90), 2)
        x1, y1, x2, y2 = record["box"]
        cv2.rectangle(shown, (x1, y1), (x2, y2), (230, 40, 40), 2)
        axes[row, col].imshow(shown)
        verdict = "hit" if record["hit"] else "miss"
        axes[row, col].set_title(f"{group} · v{record['video']} f{record['frame']}\nIoU {record['iou']:.2f} · {verdict}",
                                 fontsize=8)
        axes[row + 1, col].imshow(crop_from_box(frame, record["box"]))
        for axis in (axes[row, col], axes[row + 1, col]):
            axis.set_xticks([])
            axis.set_yticks([])
    for slot in range(len(selected), 12):
        for axis in (axes[2 * (slot // 6), slot % 6], axes[2 * (slot // 6) + 1, slot % 6]):
            axis.axis("off")
    fig.suptitle(f"{'Ped2' if DATASET == 'ped2' else 'Avenue'} alert frames at the default operating point: box (red), ground-truth mask (green), crop below",
                 fontsize=10)
    fig.tight_layout()
    save(fig, "localisation_alerts" if DATASET == "ped2" else f"localisation_alerts_{DATASET}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=sorted(SETTINGS), default="ped2")
    use(parser.parse_args().dataset)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    records, psnr_gap = localise_every_frame(device)
    worst = max(float(gap.max()) for gap in psnr_gap.values())
    print(f"max |PSNR - logged| over all frames: {worst:.4g} dB")
    if worst > 0.05:
        raise RuntimeError("This pass does not reproduce the logged evaluation; stop.")
    by_frame = {(r["video"], r["frame"]): r for rows in records.values() for r in rows}
    labels = np.load(f"data/frame_labels_{DATASET}.npy").reshape(-1)
    payload = json.loads(CALIBRATION.read_text(encoding="utf-8"))

    rows: list[dict[str, Any]] = []
    abnormal, start = [], 0
    for video, video_rows in records.items():
        length = len(video_rows) + OFFSET
        abnormal += [r for r in video_rows if labels[start + r["frame"]] == 1]
        start += length
    rows.append({"frame_set": "all ground-truth abnormal frames (reference)", "threshold_percentile": "",
                 "persistence_seconds": "", "alerts": "", **summarise(abnormal)})
    default_frames: list[dict[str, Any]] = []
    for percentile in sorted(payload["score_percentiles"], key=float):
        for seconds in PERSISTENCE_SECONDS:
            intervals = alert_intervals(percentile, seconds)
            inside = [by_frame[(v, f)] for v, alerts in intervals.items() for a, _, c, _ in alerts for f in range(a, c + 1)]
            peaks = [by_frame[(v, p)] for v, alerts in intervals.items() for *_, p in alerts]
            count = sum(len(a) for a in intervals.values())
            common = {"threshold_percentile": float(percentile), "persistence_seconds": seconds, "alerts": count}
            rows.append({"frame_set": "every frame inside an alert", **common, **summarise(inside)})
            rows.append({"frame_set": "peak frame of each alert", **common, **summarise(peaks)})
            if (percentile, seconds) == DEFAULT:
                default_frames = inside
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / f"localisation_{DATASET}.csv", rows)
    write_csv(OUT / f"localisation_{DATASET}_default_frames.csv",
              [{**r, "box": " ".join(map(str, r["box"]))} for r in default_frames])

    with_gt = [r for r in default_frames]
    first_six = with_gt[:6]
    rest = [r for r in with_gt if r not in first_six]
    lowest_six = sorted(rest, key=lambda r: (r["iou"], r["video"], r["frame"]))[:6]
    figure([("first", r) for r in first_six] + [("lowest IoU", r) for r in lowest_six])
    for row in rows[:1] + [r for r in rows if r.get("threshold_percentile") == float(DEFAULT[0])
                          and r.get("persistence_seconds") == DEFAULT[1]]:
        print(row)


if __name__ == "__main__":
    main()
