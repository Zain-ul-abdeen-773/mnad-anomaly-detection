"""Figures for the statistical, operational and retraining analyses.

Companion of ``scripts/make_figures.py`` (which calls ``build_all`` at the end),
in the same visual system (``src/viz/style.py``). Every figure reads files that
an experiment script wrote; a figure whose inputs are missing is skipped.

    python -m scripts.make_analysis_figures [--only name ...]
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from src.eval.paper import PAPER_AUC
from src.viz.style import (
    AQUA,
    GRID,
    INK,
    INK_2,
    MEMORY,
    NO_MEMORY,
    PAPER,
    VIOLET,
    WASH,
    apply_style,
    reference_line,
    save,
)

RESULTS = Path("results")
ANALYSIS = RESULTS / "analysis"
ABL = RESULTS / "ablations"
# Persistence is a magnitude: one hue, light (none) to dark (1 s).
PERSISTENCE_COLOURS = {0.0: "#a9c9f0", 0.3: "#6aa3e6", 0.5: MEMORY, 1.0: "#123f7a"}
NORMAL, ABNORMAL = "#9a9a9a", VIOLET
DATASET_NAME = {"ped2": "UCSD Ped2", "avenue": "CUHK Avenue"}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def needs(*paths: Path) -> bool:
    missing = [p for p in paths if not p.exists()]
    if missing:
        print(f"  skipped: missing {missing[0]}")
    return not missing


def summary() -> dict[str, dict[str, str]]:
    return {r["run_name"]: r for r in read_csv(RESULTS / "summary.csv")}


# ------------------------------------------------------------------ operating curve
def fig_operating_log() -> None:
    """Brief 11.4: event recall against false alarms per hour (log), one line per persistence."""
    if not needs(ANALYSIS / "operating_dense.csv", ANALYSIS / "persistence_claim.csv",
                 ANALYSIS / "operating_curve.csv"):
        return
    dense = read_csv(ANALYSIS / "operating_dense.csv")
    logged = read_csv(ANALYSIS / "operating_curve.csv")
    claim = read_csv(ANALYSIS / "persistence_claim.csv")
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2), gridspec_kw={"width_ratios": [1, 1, 0.9]})
    for axis, dataset in zip(axes[:2], ("ped2", "avenue")):
        rows = [r for r in dense if r["dataset"] == dataset]
        hours = float(rows[0]["normal_hours"])
        floor = 0.35 / hours                     # where "0 false alarms" is drawn on the log axis
        for seconds, colour in PERSISTENCE_COLOURS.items():
            sub = [r for r in rows if float(r["persistence_seconds"]) == seconds]
            points = sorted({(int(r["false_alarms"]), float(r["event_recall"])) for r in sub})
            frontier, best = [], -1.0
            for fa, recall in points:               # Pareto frontier: most recall for each false-alarm count
                if recall > best:
                    frontier.append((fa, recall))
                    best = recall
            xs = [max(fa / hours, floor) for fa, _ in frontier]
            ys = [100 * r for _, r in frontier]
            label = "no persistence" if seconds == 0 else f"{seconds:g} s ({sub[0]['persistence_frames']} frames)"
            axis.step(xs + [xs[-1] * 3], ys + [ys[-1]], where="post", color=colour, label=label)
            axis.scatter(xs, ys, s=18, color=colour, zorder=3, edgecolor="white", linewidth=0.8)
        for r in (r for r in logged if r["dataset"] == dataset and float(r["persistence_seconds"]) == 0.5):
            x = max(float(r["false_alarms_per_hour"]), floor)
            y = 100 * float(r["event_recall"])
            default = float(r["threshold_percentile"]) == 99.5
            axis.scatter(x, y, s=90 if default else 34, marker="*" if default else "D", color=INK if default else "white",
                         edgecolor=INK, linewidth=1, zorder=5)
            if float(r["threshold_percentile"]) in (90.0, 99.5):
                axis.annotate(f"P{float(r['threshold_percentile']):g}", (x, y), xytext=(6, -10 if default else 4),
                              textcoords="offset points", fontsize=7.5, color=INK_2)
        axis.axvspan(floor / 1.25, floor * 1.25, color=WASH, zorder=0)
        axis.set_xscale("log")
        top = max(float(r["false_alarms_per_hour"]) for r in rows)
        ticks = [floor] + [t for t in (1, 3, 10, 30, 100, 300, 1000, 3000) if 1 / hours * 0.99 <= t <= top * 1.5]
        if 1 / hours not in ticks:
            ticks.insert(1, 1 / hours)
        axis.set_xticks(sorted(ticks), ["0"] + [f"{t:.0f}" for t in sorted(ticks)[1:]])
        axis.minorticks_off()
        axis.set_xlim(floor / 1.6, top * 2)
        axis.set_ylim(0, 105)
        axis.set_xlabel(f"False alarms per hour (log; proxy from {hours * 3600:.0f} s of normal footage)")
        axis.set_ylabel("Event recall (%)")
        axis.set_title(f"{DATASET_NAME[dataset]}: recall against false alarms")
    axes[1].legend(loc="lower right", fontsize=7.5, title="persistence", title_fontsize=7.5)
    markers = [Line2D([], [], marker="D", color="none", markeredgecolor=INK, markerfacecolor="white", markersize=5,
                      label="calibrated percentiles (0.5 s)"),
               Line2D([], [], marker="*", color="none", markerfacecolor=INK, markeredgecolor=INK, markersize=9,
                      label="deployed default")]
    axes[0].legend(handles=markers, loc="lower right", fontsize=7.5)
    axis = axes[2]
    rows = [r for r in claim if r["dataset"] == "avenue"]
    levels = [float(r["recall_at_least"]) for r in rows]
    for seconds, colour in PERSISTENCE_COLOURS.items():
        key = f"min_false_alarms_{seconds:g}s"
        values = [int(r[key]) if r[key] != "" else np.nan for r in rows]
        axis.plot([100 * level for level in levels], values, color=colour, marker="o", markeredgecolor="white")
        axis.annotate(f"{values[-1]:.0f}", (100 * levels[-1], values[-1]), xytext=(6, 0), textcoords="offset points",
                      va="center", fontsize=8, color=INK_2)
    axis.set_xlabel("Event recall required (%)")
    axis.set_ylabel("Fewest false alarms (count)")
    axis.set_title("Avenue: the persistence claim, tested")
    axis.set_ylim(bottom=0)
    fig.tight_layout(w_pad=2)
    save(fig, "operating_curve_log")


# ------------------------------------------------------------------ bootstrap
def fig_bootstrap() -> None:
    if not needs(ANALYSIS / "bootstrap_auc.csv", ANALYSIS / "bootstrap_gain.csv"):
        return
    rows = read_csv(ANALYSIS / "bootstrap_auc.csv")
    gains = read_csv(ANALYSIS / "bootstrap_gain.csv")
    runs = summary()
    order = sorted(rows, key=lambda r: (r["dataset"] != "ped2", r["run_name"]))
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.32 * len(order) + 1.6), gridspec_kw={"width_ratios": [1.25, 1]})
    axis = axes[0]
    for y, r in enumerate(order):
        meta = runs[r["run_name"]]
        colour = MEMORY if meta["use_memory"] == "True" else NO_MEMORY
        axis.plot([100 * float(r["ci_low"]), 100 * float(r["ci_high"])], [y, y], color=colour, linewidth=3,
                  alpha=0.35, solid_capstyle="round")
        axis.scatter(100 * float(r["auc"]), y, color=colour, s=40, zorder=3, edgecolor="white")
        paper = PAPER_AUC.get((meta["dataset"], meta["variant"], meta["use_memory"] == "True"))
        if paper is not None:
            axis.scatter(paper, y, marker="D", s=26, facecolor="white", edgecolor=PAPER, zorder=2)
    axis.set_yticks(range(len(order)), [r["run_name"] for r in order], fontsize=7.5)
    axis.invert_yaxis()
    axis.grid(axis="y", visible=False)
    axis.set_xlabel("Frame AUC (%) with 95 % video-bootstrap interval")
    axis.set_title("Every run, with its uncertainty")
    axis.legend(handles=[Patch(color=MEMORY, label="memory"), Patch(color=NO_MEMORY, label="no memory"),
                         Line2D([], [], marker="D", color="none", markeredgecolor=PAPER, markerfacecolor="white",
                                label="paper")], loc="lower left", fontsize=7.5)
    axis = axes[1]
    gains = sorted(gains, key=lambda r: r["memory_run"])
    for y, r in enumerate(gains):
        low, high, gain = (100 * float(r[k]) for k in ("ci_low", "ci_high", "gain"))
        colour = MEMORY if low > 0 else NO_MEMORY if high < 0 else PAPER
        axis.plot([low, high], [y, y], color=colour, linewidth=3, alpha=0.4)
        axis.scatter(gain, y, color=colour, s=44, zorder=3, edgecolor="white")
        axis.annotate(f"{gain:+.1f}", (high, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8,
                      color=INK_2)
    axis.axvline(0, color=INK_2, linewidth=1)
    axis.set_yticks(range(len(gains)), [r["memory_run"].replace("_mem", "") for r in gains], fontsize=7.5)
    axis.invert_yaxis()
    axis.grid(axis="y", visible=False)
    axis.set_xlabel("Memory gain in AUC points (paired bootstrap, 95 %)")
    axis.set_title("Memory gain: the sign depends on the seed")
    axis.legend(handles=[Patch(color=MEMORY, label="interval above 0"), Patch(color=NO_MEMORY, label="interval below 0"),
                         Patch(color=PAPER, label="interval spans 0")], loc="upper left", fontsize=7.5)
    fig.tight_layout(w_pad=3)
    save(fig, "bootstrap_intervals")


# ------------------------------------------------------------------ latency and separation
def fig_latency_separation() -> None:
    if not needs(ANALYSIS / "event_latency.csv", ANALYSIS / "causal_scores.csv"):
        return
    latency = read_csv(ANALYSIS / "event_latency.csv")
    scores = read_csv(ANALYSIS / "causal_scores.csv")
    calibration = {d: json.loads((RESULTS / f).read_text(encoding="utf-8"))
                   for d, f in (("ped2", "calibration_ped2_e20.json"), ("avenue", "calibration_avenue_e2.json"))}
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.9), gridspec_kw={"width_ratios": [1, 1, 1.15]})
    for axis, dataset in zip(axes[:2], ("ped2", "avenue")):
        values = {label: np.array([float(r["causal_score"]) for r in scores
                                   if r["dataset"] == dataset and r["label"] == label]) for label in ("0", "1")}
        bins = np.linspace(0, 1, 51)
        for label, colour, name in (("0", NORMAL, "normal frames"), ("1", ABNORMAL, "abnormal frames")):
            axis.hist(values[label], bins=bins, density=True, color=colour, alpha=0.55, label=f"{name} ({len(values[label]):,})")
        for percentile, style in (("90.0", (0, (2, 2))), ("99.5", "-")):
            threshold = calibration[dataset]["score_percentiles"][percentile]
            axis.axvline(threshold, color=INK, linestyle=style, linewidth=1.2)
            axis.annotate(f"P{float(percentile):g}", (threshold, 1.0), xycoords=("data", "axes fraction"),
                          xytext=(3, -12), textcoords="offset points", fontsize=7.5, color=INK_2)
        axis.set_xlabel("Causal score (calibrated on normal training videos, EMA 0.3)")
        axis.set_ylabel("Density")
        axis.set_title(f"{DATASET_NAME[dataset]}: score separation")
        axis.grid(axis="x", visible=False)
        axis.legend(loc="upper left", fontsize=7.5)
    axis = axes[2]
    for offset, dataset, colour in ((-0.12, "ped2", MEMORY), (0.12, "avenue", AQUA)):
        rows = [r for r in latency if r["dataset"] == dataset]
        detected = [r for r in rows if r["detected"] == "True"]
        missed = [r for r in rows if r["detected"] != "True"]
        axis.scatter([float(r["event_seconds"]) for r in detected], [float(r["latency_seconds"]) for r in detected],
                     color=colour, s=34, edgecolor="white", label=f"{DATASET_NAME[dataset]}: {len(detected)} detected", zorder=3)
        if missed:
            axis.scatter([float(r["event_seconds"]) for r in missed], [-1.4 + offset] * len(missed), marker="x",
                         color=colour, s=30, label=f"{DATASET_NAME[dataset]}: {len(missed)} missed", zorder=3)
        floor = float(rows[0]["persistence_seconds"])
        axis.axhline(floor, color=colour, linestyle=(0, (4, 3)), linewidth=1)
    axis.axhspan(-2.0, -0.8, color=WASH, zorder=0)
    axis.text(0.99, -0.72, "missed events (below)", transform=axis.get_yaxis_transform(), ha="right", va="bottom",
              fontsize=7.5, color=INK_2)
    axis.set_ylim(bottom=-2.0)
    axis.axhline(2.0, color=INK, linewidth=1)
    axis.annotate("FYP budget 2 s", (1.0, 2.0), xycoords=("axes fraction", "data"), xytext=(-4, 4),
                  textcoords="offset points", ha="right", fontsize=7.5, color=INK_2)
    axis.set_xscale("log")
    axis.set_xlabel("Event duration (s, log)")
    axis.set_ylabel("Time from event start to alert (s)")
    axis.set_title("Detection latency at the deployed default")
    axis.legend(loc="upper left", fontsize=7, ncol=1)
    fig.tight_layout(w_pad=2)
    save(fig, "latency_and_separation")


# ------------------------------------------------------------------ retraining ablations
def _sweep_rows(runs: dict[str, dict[str, str]], spec: list[tuple[float, str]]) -> list[tuple[float, dict[str, str]]]:
    return [(value, runs[name]) for value, name in spec if name in runs]


def fig_retraining_ablations() -> None:
    """A2, A3, A6 on Ped2 prediction (2 epochs, seed 2020) with the A8 seed band and the paper default."""
    runs = summary()
    seeds = [float(runs[n]["auc"]) for n in ("ped2_pred_mem_e2_s2020", "ped2_pred_mem_s2021", "ped2_pred_mem_s2022")
             if n in runs]
    panels = (
        ("A2  Memory size M", "Number of memory items M (log)", 10,
         [(5, "ped2_pred_mem_m5_s2020"), (10, "ped2_pred_mem_e2_s2020"), (20, "ped2_pred_mem_m20_s2020"),
          (50, "ped2_pred_mem_m50_s2020")], "log"),
        ("A3  Memory loss weights", "$\\lambda_c=\\lambda_s$ (symlog)", 0.1,
         [(0.0, "ped2_pred_mem_lam0_s2020"), (0.01, "ped2_pred_mem_lam001_s2020"), (0.1, "ped2_pred_mem_e2_s2020"),
          (1.0, "ped2_pred_mem_lam1_s2020")], "symlog"),
        ("A6  Read temperature", "$\\tau$ (log)", 1.0,
         [(0.1, "ped2_pred_mem_tau01_s2020"), (0.5, "ped2_pred_mem_tau05_s2020"), (1.0, "ped2_pred_mem_e2_s2020")], "log"),
    )
    if not all(len(_sweep_rows(runs, spec)) == len(spec) for _, _, _, spec, _ in panels):
        print("  skipped: retraining ablations not finished")
        return
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 6.4), sharey="row", height_ratios=[1.25, 1])
    nomem = float(runs["ped2_pred_nomem_e2_s2020"]["auc"]) * 100
    for column, (title, xlabel, default, spec, scale) in enumerate(panels):
        points = _sweep_rows(runs, spec)
        xs = [v for v, _ in points]
        top, bottom = axes[0, column], axes[1, column]
        if seeds:
            top.axhspan(100 * min(seeds), 100 * max(seeds), color=MEMORY, alpha=0.09, zorder=0, linewidth=0)
        top.axhline(nomem, color=NO_MEMORY, linewidth=1.2, linestyle=(0, (5, 3)))
        psnr = [100 * float(r["auc_psnr_only"]) for _, r in points]
        fused = [100 * float(r["auc"]) for _, r in points]
        top.plot(xs, psnr, color=INK_2, marker="o", markersize=5, markeredgecolor="white", linewidth=1.3,
                 linestyle=(0, (3, 2)), label="PSNR only")
        top.plot(xs, fused, color=MEMORY, marker="o", markersize=7, markeredgecolor="white", linewidth=2.2,
                 label="fused (paper score)")
        for x, y in zip(xs, fused):
            top.annotate(f"{y:.1f}", (x, y), xytext=(0, 8), textcoords="offset points", ha="center",
                         fontsize=8.5, color=INK, fontweight="bold")
        dist = [100 * float(r["auc_dist_only"]) for _, r in points]
        bottom.plot(xs, dist, color=AQUA, marker="o", markersize=6, markeredgecolor="white", linewidth=1.8,
                    label="memory distance only")
        for x, y in zip(xs, dist):
            bottom.annotate(f"{y:.1f}", (x, y), xytext=(0, 7), textcoords="offset points", ha="center",
                            fontsize=8, color=INK)
        bottom.axhline(50, color=PAPER, linewidth=0.9, linestyle=(0, (2, 3)))
        for axis in (top, bottom):
            axis.axvline(default, color=PAPER, linestyle=(0, (6, 4)), linewidth=1.0, zorder=0)
            if scale == "symlog":
                axis.set_xscale("symlog", linthresh=0.01)
            else:
                axis.set_xscale("log")
            axis.set_xticks(xs, [f"{x:g}" for x in xs])
            axis.minorticks_off()
            axis.grid(axis="x", visible=False)
        top.annotate("paper", (default, 0.0), xycoords=("data", "axes fraction"), xytext=(4, 4),
                     textcoords="offset points", fontsize=7.5, color=INK_2)
        top.set_title(title, loc="left")
        bottom.set_xlabel(xlabel)
    axes[0, 0].set_ylabel("Frame AUC (%)")
    axes[1, 0].set_ylabel("Distance-only AUC (%)")
    axes[0, 0].set_ylim(87.5, 97)
    axes[1, 0].set_ylim(45, 95)
    axes[1, 2].annotate("chance", (1.0, 50), xycoords=("axes fraction", "data"), xytext=(-2, 3),
                        textcoords="offset points", ha="right", fontsize=7.5, color=INK_2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles += [Line2D([], [], color=AQUA, marker="o", label="memory distance only (bottom)"),
                Patch(color=MEMORY, alpha=0.18, label="seed range, paper setting (A8)"),
                Line2D([], [], color=NO_MEMORY, linestyle=(0, (5, 3)), label="no memory")]
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.01), fontsize=8.5)
    fig.tight_layout(rect=(0, 0.05, 1, 1), h_pad=1.5)
    save(fig, "retraining_ablations")


def fig_long_training() -> None:
    """A10 to 60 epochs, memory and no memory, with the 20-epoch runs for comparison."""
    paths = {m: ABL / "A10" / f"ped2_pred_{m}_e60_s2020" / "auc_vs_epoch.csv" for m in ("mem", "nomem")}
    if not needs(*paths.values()):
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.9), gridspec_kw={"width_ratios": [1.5, 1]})
    axis = axes[0]
    for memory, colour in (("mem", MEMORY), ("nomem", NO_MEMORY)):
        rows = sorted(read_csv(paths[memory]), key=lambda r: int(r["epoch"]))
        epochs = [int(r["epoch"]) for r in rows]
        aucs = [100 * float(r["auc"]) for r in rows]
        axis.plot(epochs, aucs, color=colour, marker="o", markeredgecolor="white",
                  label=f"{'memory' if memory == 'mem' else 'no memory'}, 60-epoch schedule")
        axis.annotate(f"{aucs[-1]:.1f}", (epochs[-1], aucs[-1]), xytext=(6, 0), textcoords="offset points",
                      va="center", fontsize=8, color=INK)
        short = ABL / "A10" / f"ped2_pred_{memory}_e20_s2020" / "auc_vs_epoch.csv"
        if short.is_file():
            rows20 = sorted(read_csv(short), key=lambda r: int(r["epoch"]))
            axis.plot([int(r["epoch"]) for r in rows20], [100 * float(r["auc"]) for r in rows20], color=colour,
                      alpha=0.45, linewidth=1.2, linestyle=(0, (3, 2)), marker="o", markersize=3,
                      label=f"{'memory' if memory == 'mem' else 'no memory'}, 20-epoch schedule")
    reference_line(axis, PAPER_AUC[("ped2", "pred", True)], "paper, memory")
    reference_line(axis, PAPER_AUC[("ped2", "pred", False)], "paper, no memory", color=AQUA)
    axis.set_xscale("log")
    axis.set_xticks([1, 2, 5, 10, 20, 40, 60], ["1", "2", "5", "10", "20", "40", "60"])
    axis.minorticks_off()
    axis.set_xlabel("Training epoch (log)")
    axis.set_ylabel("Ped2 frame AUC (%)")
    axis.set_title("A10  Training length, up to the paper's 60 epochs")
    axis.legend(loc="lower right", fontsize=7.5)
    axis = axes[1]
    for memory, colour in (("mem", MEMORY), ("nomem", NO_MEMORY)):
        log = RESULTS / f"ped2_pred_{memory}_e60_s2020" / "train_log.csv"
        if not log.is_file():
            continue
        rows = read_csv(log)
        epochs = sorted({int(r["epoch"]) for r in rows})
        mean = [np.mean([float(r["reconstruction"]) for r in rows if int(r["epoch"]) == e]) for e in epochs]
        axis.plot(epochs, mean, color=colour, label="memory" if memory == "mem" else "no memory")
    axis.set_yscale("log")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Prediction loss (MSE, log)")
    axis.set_title("Training loss over 60 epochs")
    axis.legend(fontsize=7.5)
    fig.tight_layout(w_pad=4)
    save(fig, "long_training")


def fig_robustness_grid() -> None:
    """E4 (full brief grid) and E13: AUC against corruption level, one panel per corruption."""
    if not needs(ABL / "E4.csv"):
        return
    rows = read_csv(ABL / "E4.csv")
    runs = sorted({r["run"] for r in rows})
    style = {"ped2_pred_mem_e20_s2020": (MEMORY, "-", "memory, 20 ep"),
             "ped2_pred_nomem_e20_s2020": (NO_MEMORY, "-", "no memory, 20 ep"),
             "ped2_pred_mem_e2_s2020": (MEMORY, (0, (3, 2)), "memory, 2 ep"),
             "ped2_pred_nomem_e2_s2020": (NO_MEMORY, (0, (3, 2)), "no memory, 2 ep"),
             "ped2_pred_mem_aug_s2020": (VIOLET, "-", "memory + robust training (E13), 2 ep")}
    clean = {r["run"]: 100 * float(r["auc"]) for r in rows if r["condition"] == "clean"}
    conditions = (("noise", "Gaussian noise sigma", False), ("brightness", "Brightness factor", False),
                  ("blur", "Gaussian blur kernel", False), ("jpeg", "JPEG quality", True))
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8), sharey=True)
    for axis, (kind, xlabel, reverse) in zip(axes, conditions):
        for run in runs:
            if run not in style:
                continue
            colour, line, _ = style[run]
            sub = sorted((r for r in rows if r["condition"] == kind and r["run"] == run), key=lambda r: float(r["level"]))
            xs = [float(r["level"]) for r in sub]
            ys = [100 * float(r["auc"]) for r in sub]
            if kind == "brightness" and run in clean:
                xs, ys = sorted(xs + [1.0]), [y for _, y in sorted(zip(xs + [1.0], ys + [clean[run]]))]
            elif run in clean:
                anchor = {"noise": 0.0, "blur": 1, "jpeg": 100}[kind]
                xs, ys = [anchor] + xs, [clean[run]] + ys
            axis.plot(xs, ys, color=colour, linestyle=line, marker="o", markersize=4.5, markeredgecolor="white")
        axis.set_title(kind.capitalize() if kind != "jpeg" else "JPEG compression")
        axis.set_xlabel(xlabel + (" (clean = 100)" if kind == "jpeg" else " (clean = 1)" if kind in ("brightness", "blur") else " (clean = 0)"))
        if reverse:
            axis.invert_xaxis()
    axes[0].set_ylabel("Ped2 frame AUC (%)")
    handles = [Line2D([], [], color=c, linestyle=s, label=label) for run, (c, s, label) in style.items() if run in runs]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), bbox_to_anchor=(0.5, -0.05), fontsize=8)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, "robustness_grid")


# ------------------------------------------------------------------ Avenue timelines
def _labels_by_video(dataset: str, archive, offset: int) -> dict[str, np.ndarray]:
    labels = np.load(Path("data") / f"frame_labels_{dataset}.npy").reshape(-1)
    names = sorted({k.split("__", 1)[0] for k in archive.files if k.endswith("__score")})
    out, start = {}, 0
    for name in names:
        length = len(archive[f"{name}__score"]) + offset
        out[name] = labels[start + offset:start + length]
        start += length
    return out


def fig_avenue_timelines() -> None:
    """All 21 CUHK Avenue test videos: memory and no-memory prediction scores against ground truth."""
    mem_run, nomem_run = "avenue_pred_mem_e2_s2020", "avenue_pred_nomem_e2_s2020"
    if not needs(RESULTS / mem_run / "scores.npz", RESULTS / nomem_run / "scores.npz"):
        return
    mem, nomem = np.load(RESULTS / mem_run / "scores.npz"), np.load(RESULTS / nomem_run / "scores.npz")
    labels = _labels_by_video("avenue", mem, 4)
    pv_mem = json.loads((RESULTS / mem_run / "metrics.json").read_text())["per_video_auc"]
    pv_nomem = json.loads((RESULTS / nomem_run / "metrics.json").read_text())["per_video_auc"]
    fig, axes = plt.subplots(3, 7, figsize=(15.5, 6.0), sharey=True)
    for axis, name in zip(axes.flat, sorted(labels)):
        y = labels[name]
        x = np.arange(4, 4 + len(y))
        axis.fill_between(x, 0, 1.05, where=y.astype(bool), color=WASH, step="mid", linewidth=0, zorder=0)
        axis.plot(x, nomem[f"{name}__score"], color=NO_MEMORY, linewidth=0.9, zorder=2)
        axis.plot(x, mem[f"{name}__score"], color=MEMORY, linewidth=1.1, zorder=3)
        a, b = pv_mem.get(name), pv_nomem.get(name)
        axis.set_title(f"Video {name}", fontsize=9, loc="left")
        if a is not None and b is not None:
            axis.text(1.0, 1.02, f"{100 * a:.0f} / {100 * b:.0f}", transform=axis.transAxes,
                      fontsize=7.5, color=INK_2, ha="right", va="bottom")
        axis.set_ylim(0, 1.05)
        axis.grid(axis="x", visible=False)
        axis.tick_params(labelsize=7)
    for axis in axes[-1]:
        axis.set_xlabel("Frame", fontsize=8)
    for axis in axes[:, 0]:
        axis.set_ylabel("Score", fontsize=8)
    handles = [Line2D([], [], color=MEMORY, label="Memory"),
               Line2D([], [], color=NO_MEMORY, label="No memory"),
               Patch(facecolor=WASH, label="Ground-truth abnormal"),
               Line2D([], [], color="none", label="top right: per-video AUC, memory / no memory")]
    fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.035), fontsize=9)
    fig.tight_layout(h_pad=1.2, w_pad=0.6)
    save(fig, "avenue_score_timelines")


# ------------------------------------------------------------------ score space
def fig_score_space() -> None:
    """Where normal and abnormal frames fall in the (PSNR term, memory-distance term) plane."""
    runs = [("ped2", "ped2_pred_mem_e2_s2020", 0.6), ("avenue", "avenue_pred_mem_e2_s2020", 0.6)]
    if not needs(*(RESULTS / run / "scores.npz" for _, run, _ in runs)):
        return
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.0))
    for axis, (dataset, run, lam) in zip(axes, runs):
        archive = np.load(RESULTS / run / "scores.npz")
        p, d, y = archive["psnr_score"], archive["distance_score"], archive["labels"].astype(bool)
        m = json.loads((RESULTS / run / "metrics.json").read_text())
        # Abnormal first, normal on top: the smaller normal cluster must stay visible.
        axis.scatter(p[y], d[y], s=5, color=ABNORMAL, alpha=0.35, linewidth=0, rasterized=True)
        axis.scatter(p[~y], d[~y], s=5, color="#6f6f6f", alpha=0.35, linewidth=0, rasterized=True)
        # Iso-score lines of the fused score S = lam * p + (1 - lam) * d.
        xs = np.linspace(0, 1, 50)
        for level in (0.2, 0.4, 0.6, 0.8):
            axis.plot(xs, (level - lam * xs) / (1 - lam), color=INK_2, linewidth=0.7, linestyle=(0, (3, 3)))
            # Label where the line enters the square: the left edge, else the top edge.
            left = level / (1 - lam)
            x0, y0 = (0.045, left - 0.035) if left < 0.97 else ((level - (1 - lam)) / lam + 0.045, 0.965)
            axis.text(x0, y0, f"S = {level}", fontsize=7.5, color=INK_2, ha="left", va="top")
        axis.set(xlim=(0, 1), ylim=(0, 1), xlabel="PSNR term  1 \u2212 g(PSNR)",
                 ylabel="Memory term  g(D)")
        axis.set_title(f"{DATASET_NAME[dataset]} \u00b7 prediction with memory", loc="left")
        text = (f"AUC  PSNR only {100 * m['auc_psnr_only']:.1f}\n"
                f"AUC  distance only {100 * m['auc_dist_only']:.1f}\n"
                f"AUC  fused (\u03bb = {lam}) {100 * m['auc']:.1f}")
        axis.text(0.98, 0.03, text, transform=axis.transAxes, ha="right", va="bottom", fontsize=8.5,
                  color=INK, bbox={"facecolor": "white", "edgecolor": GRID, "boxstyle": "round,pad=0.4"})
    handles = [Line2D([], [], marker="o", linestyle="none", color="#6f6f6f", label="normal frame"),
               Line2D([], [], marker="o", linestyle="none", color=ABNORMAL, label="abnormal frame"),
               Line2D([], [], color=INK_2, linestyle=(0, (3, 3)), label="equal fused score")]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout()
    save(fig, "score_space")


FIGURES: dict[str, Callable[[], None]] = {
    "operating_log": fig_operating_log,
    "bootstrap": fig_bootstrap,
    "latency": fig_latency_separation,
    "retraining": fig_retraining_ablations,
    "long_training": fig_long_training,
    "robustness_grid": fig_robustness_grid,
    "avenue_timelines": fig_avenue_timelines,
    "score_space": fig_score_space,
}


def build_all(only: list[str] | None = None) -> None:
    """Draw each figure; one whose inputs are not on disk yet (a fresh clone) is skipped, not fatal."""
    for name in only or FIGURES:
        try:
            FIGURES[name]()
        except FileNotFoundError as missing:
            print(f"figure: {name} skipped ({missing.filename} not found)")
            continue
        print(f"figure: {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="*", choices=sorted(FIGURES), default=None)
    args = parser.parse_args()
    apply_style()
    build_all(args.only)


if __name__ == "__main__":
    main()
