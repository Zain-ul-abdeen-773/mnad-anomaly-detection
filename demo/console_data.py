"""Read-only data layer for the operations console.

Everything the console shows comes from files that the experiment scripts
wrote (``results/`` and ``report/figures/``) or from the shared streaming
pipeline in ``scripts/run_on_video.py``. This module holds no scoring logic
and invents no numbers: when a source file is missing, the console says so
and names the command that produces it.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.eval.paper import PAPER_AUC

RESULTS = Path("results")
FIGURES = Path("report/figures")
DATASET_ROOT = Path("dataset")

DEFAULT_MODELS: dict[str, tuple[str, str]] = {
    "ped2": ("checkpoints/ped2_pred_mem_e20_s2020/epoch_20.pt", "results/calibration_ped2_e20.json"),
    "avenue": ("checkpoints/avenue_pred_mem_e2_s2020/best.pt", "results/calibration_avenue_e2.json"),
}
DATASET_LABEL = {"ped2": "UCSD Ped2", "avenue": "CUHK Avenue"}


@dataclass(frozen=True)
class Figure:
    """A report figure and the one-sentence reading the console shows under it."""

    name: str
    title: str
    caption: str

    @property
    def path(self) -> Path:
        return FIGURES / f"{self.name}.png"


EVIDENCE_FIGURES: tuple[Figure, ...] = (
    Figure("headline_vs_paper", "Headline AUC against the paper",
           "Filled dots are our runs, hollow grey diamonds are the published numbers (paper)."),
    Figure("memory_effect_seeds", "Memory effect across seeds",
           "Ped2 prediction, 2 epochs, three seeds: the memory gain is inside seed noise."),
    Figure("auc_vs_epoch", "AUC against training length",
           "Longer training helps the no-memory model and not the memory model on Ped2."),
    Figure("training_dynamics", "Training dynamics",
           "Loss, busiest-item share and the two memory losses over the 20-epoch runs."),
    Figure("roc_curves", "ROC curves", "Frame-level ROC on the full test sets."),
    Figure("ped2_score_timelines", "Score timelines", "Per-frame score with ground-truth intervals shaded."),
    Figure("per_video_auc_heatmap", "Per-video AUC", "Where each model wins and loses, video by video."),
    Figure("score_decomposition", "Score decomposition",
           "Prediction PSNR carries the score; the memory distance adds little."),
    Figure("score_sweeps", "Score sweeps (test set)", "Lambda and smoothing sweeps, labelled as test-set sweeps."),
    Figure("update_policy_distance", "Update policy and distance",
           "A5 test-time update policy and A7 MSE vs L2 feature distance."),
    Figure("spatial_scoring", "Local scoring (E1)", "Worst-patch PSNR and top-k distance against the global score."),
    Figure("ensemble", "Reconstruction + prediction ensemble (E12)", "Late fusion of the two variants."),
    Figure("robustness_grid", "Robustness (E4, E13)", "AUC against corruption strength for five models, including the augmented one."),
    Figure("online_price", "Price of online scoring", "Offline per-video min-max against causal calibrated scoring."),
    Figure("operating_curve", "Operating curve", "Event recall and false-alarm count against the threshold."),
    Figure("speed", "Throughput", "Frames per second by precision and runtime; bars start at zero."),
    Figure("dataset_labels", "Test-set label balance", "Ped2 is 82 % abnormal frames; Avenue is 25 %."),
    Figure("bootstrap_intervals", "Video bootstrap",
           "95 % intervals for every AUC and every memory gain; the gain's sign depends on the seed."),
    Figure("score_space", "The two score terms",
           "Every frame by PSNR term and memory term: why fusion helps on Avenue and not on Ped2."),
    Figure("avenue_score_timelines", "Avenue score timelines", "All 21 Avenue test videos against ground truth."),
    Figure("operating_curve_log", "Recall against false alarms per hour",
           "Pareto line per persistence window; persistence cuts Avenue false alarms at equal recall."),
    Figure("latency_and_separation", "Detection latency and score separation",
           "Time from event onset to alert, and the causal score of normal and abnormal frames."),
)

MEMORY_FIGURES: tuple[Figure, ...] = (
    Figure("memory_space", "Memory space",
           "Queries sit on two or three items, the same for normal and abnormal frames."),
    Figure("localisation_maps", "Localisation maps",
           "Prediction error highlights the anomaly; the memory distance map fires on borders."),
    Figure("localisation_alerts", "Alert boxes against ground truth",
           "Ped2 pixel masks: box centre on the anomaly in 96 % of alert frames; first six and six worst shown."),
    Figure("localisation_alerts_avenue", "Avenue alert boxes",
           "Centre on the anomaly in 90 % of alert frames, but the box covers only the moving part of a close person."),
    Figure("retraining_ablations", "Retraining the memory (A2, A3, A6)",
           "Memory size, loss weights and temperature: PSNR alone stays flat, the distance term moves."),
    Figure("memory_ablation_usage", "Memory use of the retrained models",
           "Items used and the busiest item's share; loss weight 1 crosses the 90 % collapse warning."),
    Figure("memory_assignment", "What each item stands for", "Nearest item per position: walkway and background."),
    Figure("memory_attention", "Read weights", "Softmax read weights of all ten items over one abnormal frame."),
    Figure("memory_query_space", "Queries at the anomaly",
           "Inside the mask, queries sit about ten times further from their item than at the same place in normal frames."),
    Figure("failure_cases", "Failure cases", "Selected by a fixed rule, not by hand."),
)

NOT_RUN: tuple[tuple[str, str], ...] = (
    ("ShanghaiTech", "archive incomplete (parts ae/ag missing); not run"),
    ("Campus footage", "no consented footage; not run"),
    ("Jetson deployment", "no device; not run"),
)


# ------------------------------------------------------------------- helpers
def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _float(value: str | None) -> float | None:
    try:
        return float(value) if value not in (None, "") else None
    except ValueError:
        return None


def missing_note(path: Path, command: str) -> str:
    return f"`{path.as_posix()}` is not present in this checkout. Produce it with `{command}`."


# ------------------------------------------------------------------- sources
def sample_sources(root: Path = DATASET_ROOT) -> list[tuple[str, str]]:
    """Every benchmark test video found on disk, as dropdown ``(label, path)`` pairs."""
    choices: list[tuple[str, str]] = []
    for dataset in ("ped2", "avenue"):
        frames = root / dataset / "testing" / "frames"
        if not frames.is_dir():
            continue
        for video in sorted(path for path in frames.iterdir() if path.is_dir()):
            choices.append((f"{DATASET_LABEL[dataset]}  ·  test video {video.name}", str(video)))
    return choices


def dataset_of(source: str | None) -> str:
    """Which benchmark a frame folder belongs to; uploads default to Ped2's model."""
    if source and "avenue" in Path(source).parts:
        return "avenue"
    return "ped2"


# ------------------------------------------------------------------- tables
def headline_rows(results: Path = RESULTS) -> list[list[Any]]:
    """Seed-2020 headline runs with the published number beside each one."""
    rows = []
    for row in read_csv(results / "summary.csv"):
        if row.get("seed") != "2020" or row["run_name"].endswith("_pilot"):
            continue
        memory = row["use_memory"] == "True"
        auc = _float(row["auc"])
        paper = PAPER_AUC.get((row["dataset"], row["variant"], memory))
        rows.append([
            DATASET_LABEL.get(row["dataset"], row["dataset"]),
            "prediction" if row["variant"] == "pred" else "reconstruction",
            "memory" if memory else "no memory",
            int(float(row["configured_epochs"])),
            round(100 * auc, 2) if auc is not None else None,
            paper,
            round(100 * auc - paper, 2) if auc is not None and paper is not None else None,
        ])
    rows.sort(key=lambda r: (r[0], r[1], r[3], r[2]))
    return rows


HEADLINE_HEADERS = ["Dataset", "Variant", "Memory", "Epochs", "AUC % (ours)", "AUC % (paper)", "Gap (pts)"]


def operating_rows(results: Path = RESULTS) -> list[dict[str, str]]:
    return read_csv(results / "analysis" / "operating_curve.csv")


def operating_options(rows: list[dict[str, str]], dataset: str) -> tuple[list[str], list[str]]:
    """Threshold percentiles and persistence values available for one dataset."""
    subset = [r for r in rows if r["dataset"] == dataset]
    percentiles = sorted({r["threshold_percentile"] for r in subset}, key=float)
    persistence = sorted({r["persistence_seconds"] for r in subset}, key=float)
    return percentiles, persistence


def operating_point(
    rows: list[dict[str, str]], dataset: str, percentile: str, persistence: str
) -> dict[str, Any] | None:
    """Look up one measured operating point; returns ``None`` if it was not measured."""
    for row in rows:
        if (row["dataset"] == dataset and float(row["threshold_percentile"]) == float(percentile)
                and float(row["persistence_seconds"]) == float(persistence)):
            normal_seconds = float(row["normal_hours"]) * 3600.0
            latency = _float(row.get("mean_alert_latency_s"))
            return {
                "events_detected": int(row["events_detected"]),
                "events": int(row["events"]),
                "event_recall": float(row["event_recall"]),
                "false_alarms": int(row["false_alarms"]),
                "normal_seconds": normal_seconds,
                "false_alarms_per_hour": float(row["false_alarms_per_hour"]),
                "alerts": int(row["alerts"]),
                "threshold": float(row["threshold"]),
                "persistence_frames": int(row["persistence_frames"]),
                "fps": float(row["fps_assumption"]),
                "latency_s": latency,
            }
    return None


def _device(name: str) -> str:
    """Short device label: GPU model name, or "CPU" for a CPU identification string."""
    if "NVIDIA" in name:
        return name.replace("NVIDIA GeForce ", "")
    return "CPU"


SPEED_HEADERS = ["Setting", "Device", "ms / frame", "Frames / s", "Note"]


def speed_rows(results: Path = RESULTS) -> list[list[Any]]:
    rows = []
    for row in read_csv(results / "analysis" / "speed_table.csv"):
        rows.append([
            row["setting"],
            _device(row["device_name"]),
            round(float(row["ms_per_frame"]), 1),
            round(float(row["fps"]), 1),
            row.get("note", ""),
        ])
    return rows


ALERT_HEADERS = ["Alert", "Start frame", "Raised at", "End frame", "Duration (frames)",
                 "Peak frame", "Peak score", "Box confident"]


def alert_table(alerts: list[dict[str, Any]]) -> list[list[Any]]:
    return [
        [
            f"#{row['alert_id']:03d}",
            row["start_frame"],
            row["raised_at_frame"],
            row["end_frame"],
            row["end_frame"] - row["start_frame"] + 1,
            row["peak_frame"],
            round(float(row["score"]), 3),
            "yes" if row["confident"] else "no",
        ]
        for row in alerts
    ]


def calibration_summary(path: str | Path) -> dict[str, Any]:
    """The fields of a normal-only calibration file that the console displays."""
    file = Path(path)
    if not file.is_file():
        return {}
    payload = json.loads(file.read_text(encoding="utf-8"))
    return {
        "checkpoint": payload.get("checkpoint", ""),
        "split": payload.get("source_split", ""),
        "videos": ", ".join(payload.get("source_videos", [])),
        "score_lambda": payload.get("score_lambda"),
        "percentiles": payload.get("score_percentiles", {}),
    }
