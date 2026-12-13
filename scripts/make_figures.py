"""Build every report figure from files under results/ (no model is run).

Run after the experiments and ``scripts.run_offline_analyses``:

    python -m scripts.make_figures

Each figure is written to report/figures/<name>.pdf (vector, for LaTeX) and
.png (for the README and the demo console). Paper numbers are the only values
typed here; they are the published CVPR 2020 frame-level AUCs, always drawn
in grey and labelled "paper". A figure whose inputs do not exist is skipped
with a message instead of being drawn from invented data.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Callable

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from sklearn.metrics import roc_auc_score, roc_curve

from src.eval.paper import PAPER_AUC
from src.viz.style import (
    AQUA,
    AXIS,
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
ABL = RESULTS / "ablations"

# --------------------------------------------------------------------------- io
def metrics(run: str) -> dict[str, Any]:
    return json.loads((RESULTS / run / "metrics.json").read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def videos(archive) -> list[str]:
    return sorted({k.split("__", 1)[0] for k in archive.files if k.endswith("__score")})


def labels_by_video(dataset: str, archive, offset: int) -> dict[str, np.ndarray]:
    labels = np.load(Path("data") / f"frame_labels_{dataset}.npy").reshape(-1)
    out, start = {}, 0
    for name in videos(archive):
        length = len(archive[f"{name}__score"]) + offset
        out[name] = labels[start + offset : start + length]
        start += length
    return out


def pct(value: float) -> str:
    return f"{100 * value:.1f}"


def _text_on(color: str) -> str:
    r, g, b = to_rgb(color)
    return INK if 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.55 else "white"


# ---------------------------------------------------------------------- figures
def fig_headline() -> None:
    """Our Level A AUC next to the paper, all eight MUST configurations."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharex=True)
    for axis, dataset in zip(axes, ("ped2", "avenue")):
        rows = [("recon", False), ("recon", True), ("pred", False), ("pred", True)]
        for y, (variant, memory) in enumerate(rows):
            run = f"{dataset}_{variant}_{'mem' if memory else 'nomem'}_e2_s2020"
            ours = 100 * metrics(run)["auc"]
            paper = PAPER_AUC[(dataset, variant, memory)]
            color = MEMORY if memory else NO_MEMORY
            axis.plot([ours, paper], [y, y], color=GRID, linewidth=3, zorder=1,
                      solid_capstyle="round")
            axis.scatter(paper, y, s=70, facecolor="white", edgecolor=PAPER,
                         linewidth=1.6, zorder=3, marker="D")
            axis.scatter(ours, y, s=80, color=color, edgecolor="white", linewidth=2, zorder=4)
            axis.annotate(f"{ours:.1f}", (ours, y), xytext=(0, 9), textcoords="offset points",
                          ha="center", fontsize=8.5, color=INK, weight="semibold")
            axis.annotate(f"{paper:.1f}", (paper, y), xytext=(0, -15), textcoords="offset points",
                          ha="center", fontsize=8, color=INK_2)
        axis.set_yticks(range(4), ["Reconstruction\nno memory", "Reconstruction\nmemory",
                                   "Prediction\nno memory", "Prediction\nmemory"])
        axis.set_ylim(-0.7, 3.7)
        axis.set_title("UCSD Ped2" if dataset == "ped2" else "CUHK Avenue")
        axis.grid(axis="y", visible=False)
        axis.set_xlabel("Frame-level ROC AUC (%)")
    axes[0].set_xlim(76, 100)
    handles = [
        Line2D([], [], marker="o", color="none", markerfacecolor=MEMORY, markersize=8,
               label="Ours, memory (2 epochs)"),
        Line2D([], [], marker="o", color="none", markerfacecolor=NO_MEMORY, markersize=8,
               label="Ours, no memory (2 epochs)"),
        Line2D([], [], marker="D", color="none", markerfacecolor="white",
               markeredgecolor=PAPER, markersize=7, label="Paper (60 epochs)"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    save(fig, "headline_vs_paper")


def fig_memory_effect() -> None:
    """A1 slopegraph (seed 2020) and A8 seed spread on Ped2 prediction."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.6),
                                      gridspec_kw={"width_ratios": [1.25, 1]})
    configs = [("ped2", "pred"), ("ped2", "recon"), ("avenue", "pred"), ("avenue", "recon")]
    for x, (dataset, variant) in enumerate(configs):
        off = 100 * metrics(f"{dataset}_{variant}_nomem_e2_s2020")["auc"]
        on = 100 * metrics(f"{dataset}_{variant}_mem_e2_s2020")["auc"]
        left.plot([x - 0.18, x + 0.18], [off, on], color=AXIS, linewidth=1.5, zorder=1)
        left.scatter(x - 0.18, off, s=70, color=NO_MEMORY, edgecolor="white", linewidth=2, zorder=3)
        left.scatter(x + 0.18, on, s=70, color=MEMORY, edgecolor="white", linewidth=2, zorder=3)
        left.annotate(f"+{on - off:.1f} pts", (x, max(on, off)), xytext=(0, 10),
                      textcoords="offset points", ha="center", fontsize=8.5,
                      weight="semibold", color=INK)
    left.set_xticks(range(4), [f"{d.title()}\n{v.title()}" for d, v in configs])
    left.set_ylabel("Frame-level ROC AUC (%)")
    left.set_ylim(77, 97)
    left.set_xlim(-0.6, 3.6)
    left.grid(axis="x", visible=False)
    left.set_title("A1  Memory on vs off, seed 2020, 2 epochs")

    seeds = (2020, 2021, 2022)
    for x, (memory, color) in enumerate(((False, NO_MEMORY), (True, MEMORY))):
        values = []
        for seed in seeds:
            run = (f"ped2_pred_{'mem' if memory else 'nomem'}_e2_s2020" if seed == 2020
                   else f"ped2_pred_{'mem' if memory else 'nomem'}_s{seed}")
            values.append(100 * metrics(run)["auc"])
        values = np.array(values)
        jitter = np.array([-0.08, 0.0, 0.08])
        right.scatter(x + jitter, values, s=60, color=color, edgecolor="white", linewidth=2, zorder=3)
        for xi, v, s in zip(x + jitter, values, seeds):
            right.annotate(str(s), (xi, v), xytext=(10, -3), textcoords="offset points",
                           fontsize=7.5, color=INK_2)
        mean, sd = values.mean(), values.std(ddof=1)
        right.errorbar(x + 0.32, mean, yerr=sd, fmt="o", color=INK, markersize=6,
                       capsize=4, linewidth=1.4, zorder=4)
        right.annotate(f"{mean:.1f} ± {sd:.1f}", (x + 0.32, mean), xytext=(8, 0),
                       textcoords="offset points", va="center", fontsize=8.5, weight="semibold")
    right.set_xticks([0.1, 1.1], ["No memory", "Memory"])
    right.set_xlim(-0.4, 1.9)
    right.set_ylim(87, 97)
    right.grid(axis="x", visible=False)
    right.set_ylabel("Frame-level ROC AUC (%)")
    right.set_title("A8  Three seeds, Ped2 prediction (mean ± SD)")
    fig.tight_layout(w_pad=3)
    save(fig, "memory_effect_seeds")


def fig_epochs() -> None:
    """A10: AUC versus epoch for the matched 20-epoch runs."""
    fig, axis = plt.subplots(figsize=(7.6, 3.8))
    for memory, color, name in ((True, MEMORY, "Memory"), (False, NO_MEMORY, "No memory")):
        run = f"ped2_pred_{'mem' if memory else 'nomem'}_e20_s2020"
        rows = read_csv(ABL / "A10" / run / "auc_vs_epoch.csv")
        x = [int(r["epoch"]) for r in rows]
        y = [100 * float(r["auc"]) for r in rows]
        axis.plot(x, y, color=color, marker="o", markeredgecolor="white",
                  markeredgewidth=1.8, markersize=8, label=f"{name} (T_max = 20 schedule)", zorder=3)
        axis.annotate(f"{y[-1]:.1f}", (x[-1], y[-1]), xytext=(7, 0), textcoords="offset points",
                      va="center", fontsize=8.5, weight="semibold")
        level_a = 100 * metrics(f"ped2_pred_{'mem' if memory else 'nomem'}_e2_s2020")["auc"]
        axis.scatter(2, level_a, s=70, facecolor="white", edgecolor=color, linewidth=2, zorder=4)
    reference_line(axis, 97.0, "paper, memory 97.0")
    reference_line(axis, 94.3, "paper, no memory 94.3")
    axis.set_xscale("log", base=2)
    axis.set_xticks([1, 2, 3, 5, 10, 20], ["1", "2", "3", "5", "10", "20"])
    axis.set_xlabel("Training epoch (log scale)")
    axis.set_ylabel("Frame-level ROC AUC (%)")
    axis.set_ylim(77, 99)
    handles, labels = axis.get_legend_handles_labels()
    handles.append(Line2D([], [], marker="o", color="none", markerfacecolor="white",
                          markeredgecolor=INK_2, markersize=8, markeredgewidth=2))
    labels.append("Separate 2-epoch run (T_max = 2)")
    axis.legend(handles, labels, loc="lower right")
    axis.set_title("A10  How long does the memory need? Ped2 prediction, seed 2020")
    fig.tight_layout()
    save(fig, "auc_vs_epoch")


def fig_training() -> None:
    """Loss curves, memory-usage share and memory losses from train_log.csv."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    for memory, color, name in ((True, MEMORY, "Memory"), (False, NO_MEMORY, "No memory")):
        rows = read_csv(RESULTS / f"ped2_pred_{'mem' if memory else 'nomem'}_e20_s2020" / "train_log.csv")
        ends = [r for r in rows if r["iteration"] == "epoch_end"]
        axes[0].plot([int(r["epoch"]) for r in ends], [float(r["loss"]) for r in ends],
                     color=color, marker="o", markersize=5, label=name)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Mean training loss (log)")
    axes[0].set_title("Training loss, 20-epoch runs")
    axes[0].legend()

    for run, style, name in (("ped2_pred_mem_e20_s2020", "-", "20-epoch run"),
                             ("ped2_pred_mem_e2_s2020", (0, (1, 1.5)), "2-epoch run")):
        rows = [r for r in read_csv(RESULTS / run / "train_log.csv")
                if r["iteration"] != "epoch_end" and r["max_item_share"]]
        steps_per_epoch = max(int(r["iteration"]) for r in rows) + 50
        x = [(int(r["epoch"]) - 1) + int(r["iteration"]) / steps_per_epoch for r in rows]
        axes[1].plot(x, [float(r["max_item_share"]) for r in rows], color=MEMORY,
                     linestyle=style, linewidth=1.6, label=name)
    axes[1].axhline(0.9, color=PAPER, linestyle=(0, (6, 4)), linewidth=1.4)
    axes[1].text(0.2, 0.92, "collapse warning (0.9)", fontsize=8, color=INK_2)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Share of queries on busiest item")
    axes[1].set_title("Memory usage (max_item_share)")
    axes[1].legend(loc="lower right")

    rows = [r for r in read_csv(RESULTS / "ped2_pred_mem_e20_s2020" / "train_log.csv")
            if r["iteration"] != "epoch_end"]
    steps_per_epoch = max(int(r["iteration"]) for r in rows) + 50
    x = [(int(r["epoch"]) - 1) + int(r["iteration"]) / steps_per_epoch for r in rows]
    axes[2].plot(x, [float(r["separateness"]) for r in rows], color=VIOLET, linewidth=1.4,
                 label="Separateness (triplet)")
    axes[2].plot(x, [max(float(r["compactness"]), 1e-9) for r in rows], color=AQUA,
                 linewidth=1.4, label="Compactness (MSE)")
    axes[2].set_yscale("log")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Loss term (log)")
    axes[2].set_title("Memory losses, 20-epoch memory run")
    axes[2].text(20.4, 3e-2, "separateness\n(triplet)", fontsize=8, color=INK_2, va="center")
    axes[2].text(20.4, 1e-6, "compactness\n(MSE)", fontsize=8, color=INK_2, va="center")
    axes[2].set_xlim(-0.5, 20.3)
    fig.tight_layout(w_pad=2.5)
    save(fig, "training_dynamics")


def fig_roc() -> None:
    panels = [
        ("Ped2 prediction, 2 epochs", "ped2", "ped2_pred_mem_e2_s2020", "ped2_pred_nomem_e2_s2020"),
        ("Ped2 prediction, 20 epochs", "ped2", "ped2_pred_mem_e20_s2020", "ped2_pred_nomem_e20_s2020"),
        ("Avenue prediction, 2 epochs", "avenue", "avenue_pred_mem_e2_s2020", "avenue_pred_nomem_e2_s2020"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.7))
    for axis, (title, _dataset, mem, nomem) in zip(axes, panels):
        for run, color, name in ((mem, MEMORY, "Memory"), (nomem, NO_MEMORY, "No memory")):
            archive = np.load(RESULTS / run / "scores.npz")
            fpr, tpr, _ = roc_curve(archive["labels"], archive["scores"])
            auc = roc_auc_score(archive["labels"], archive["scores"])
            axis.plot(fpr, tpr, color=color, label=f"{name}  AUC {100 * auc:.1f}")
        axis.plot([0, 1], [0, 1], color=AXIS, linestyle=(0, (6, 4)), linewidth=1.2)
        axis.set_aspect("equal")
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1.01)
        axis.set_xlabel("False positive rate")
        axis.set_title(title)
        axis.legend(loc="lower right")
    axes[0].set_ylabel("True positive rate")
    fig.tight_layout(w_pad=2)
    save(fig, "roc_curves")


def fig_timelines() -> None:
    """Per-video score curves against ground truth, all 12 Ped2 test videos."""
    mem = np.load(RESULTS / "ped2_pred_mem_e2_s2020" / "scores.npz")
    nomem = np.load(RESULTS / "ped2_pred_nomem_e2_s2020" / "scores.npz")
    labels = labels_by_video("ped2", mem, 4)
    names = videos(mem)
    pv_mem = metrics("ped2_pred_mem_e2_s2020")["per_video_auc"]
    pv_nomem = metrics("ped2_pred_nomem_e2_s2020")["per_video_auc"]
    fig, axes = plt.subplots(3, 4, figsize=(12, 6.4), sharey=True)
    for axis, name in zip(axes.flat, names):
        y = labels[name]
        x = np.arange(4, 4 + len(y))
        axis.fill_between(x, 0, 1.05, where=y.astype(bool), color=WASH, step="mid",
                          linewidth=0, zorder=0)
        axis.plot(x, nomem[f"{name}__score"], color=NO_MEMORY, linewidth=1.3, zorder=2)
        axis.plot(x, mem[f"{name}__score"], color=MEMORY, linewidth=1.5, zorder=3)
        a, b = pv_mem.get(name), pv_nomem.get(name)
        subtitle = (f"AUC  mem {100 * a:.0f} · no-mem {100 * b:.0f}"
                    if a is not None and b is not None else "single-class video")
        axis.set_title(f"Video {name}", fontsize=9.5)
        axis.text(0.0, 1.02, subtitle, transform=axis.transAxes, fontsize=7.5, color=INK_2,
                  ha="left", va="bottom")
        axis.title.set_position((0.0, 1.12))
        axis.set_ylim(0, 1.05)
        axis.grid(axis="x", visible=False)
    for axis in axes[-1]:
        axis.set_xlabel("Frame index")
    for axis in axes[:, 0]:
        axis.set_ylabel("Anomaly score")
    handles = [Line2D([], [], color=MEMORY, label="Memory"),
               Line2D([], [], color=NO_MEMORY, label="No memory"),
               Patch(facecolor=WASH, label="Ground-truth abnormal frames")]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(h_pad=1.6)
    save(fig, "ped2_score_timelines")


def fig_per_video_heatmap() -> None:
    runs = [("ped2_recon_nomem_e2_s2020", "Recon\nno-mem"), ("ped2_recon_mem_e2_s2020", "Recon\nmem"),
            ("ped2_pred_nomem_e2_s2020", "Pred\nno-mem"), ("ped2_pred_mem_e2_s2020", "Pred\nmem"),
            ("ped2_pred_nomem_e20_s2020", "Pred no-mem\n20 ep"), ("ped2_pred_mem_e20_s2020", "Pred mem\n20 ep")]
    avenue = [("avenue_recon_nomem_e2_s2020", "Recon\nno-mem"), ("avenue_recon_mem_e2_s2020", "Recon\nmem"),
              ("avenue_pred_nomem_e2_s2020", "Pred\nno-mem"), ("avenue_pred_mem_e2_s2020", "Pred\nmem")]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 6.2), gridspec_kw={"width_ratios": [6, 4]})
    cmap = plt.get_cmap("Blues")
    for axis, group, title in ((axes[0], runs, "UCSD Ped2"), (axes[1], avenue, "CUHK Avenue")):
        names = sorted(metrics(group[0][0])["per_video_auc"])
        grid = np.full((len(names), len(group)), np.nan)
        for j, (run, _) in enumerate(group):
            pv = metrics(run)["per_video_auc"]
            for i, n in enumerate(names):
                if pv.get(n) is not None:
                    grid[i, j] = 100 * pv[n]
        image = axis.imshow(np.ma.masked_invalid(grid), cmap=cmap, vmin=40, vmax=100, aspect="auto")
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                if np.isnan(grid[i, j]):
                    axis.text(j, i, "n/a", ha="center", va="center", fontsize=7, color=INK_2)
                else:
                    shade = cmap((grid[i, j] - 40) / 60)
                    r, g, b, _ = shade
                    ink = INK if 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.55 else "white"
                    axis.text(j, i, f"{grid[i, j]:.0f}", ha="center", va="center",
                              fontsize=7.5, color=ink)
        axis.set_xticks(range(len(group)), [label for _, label in group], fontsize=8)
        axis.set_yticks(range(len(names)), names, fontsize=8)
        axis.set_ylabel("Test video")
        axis.set_title(title)
        axis.grid(False)
        axis.tick_params(axis="x", top=True, labeltop=True, bottom=False, labelbottom=False)
        for spine in axis.spines.values():
            spine.set_visible(False)
    bar = fig.colorbar(image, ax=axes, shrink=0.6, pad=0.02)
    bar.set_label("Per-video ROC AUC (%)")
    bar.outline.set_visible(False)
    save(fig, "per_video_auc_heatmap")


def fig_decomposition() -> None:
    """A9: which signal carries the memory benefit?"""
    runs = [("ped2_pred_mem_e2_s2020", "Ped2 pred\n2 ep"), ("ped2_pred_mem_e20_s2020", "Ped2 pred\n20 ep"),
            ("ped2_recon_mem_e2_s2020", "Ped2 recon\n2 ep"), ("avenue_pred_mem_e2_s2020", "Avenue pred\n2 ep"),
            ("avenue_recon_mem_e2_s2020", "Avenue recon\n2 ep")]
    fig, axis = plt.subplots(figsize=(9.5, 3.6))
    series = (("auc_psnr_only", "PSNR only (λ = 1)", VIOLET, -0.22),
              ("auc_dist_only", "Memory distance only (λ = 0)", AQUA, 0.0),
              ("auc", "Fused, λ = 0.6 (paper)", INK, 0.22))
    for x, (run, _) in enumerate(runs):
        m = metrics(run)
        for key, _label, color, shift in series:
            value = 100 * m[key]
            axis.plot([x + shift, x + shift], [40, value], color=GRID, linewidth=2, zorder=1)
            axis.scatter(x + shift, value, s=60, color=color, edgecolor="white", linewidth=1.8, zorder=3)
            axis.annotate(f"{value:.0f}", (x + shift, value), xytext=(0, 7), textcoords="offset points",
                          ha="center", fontsize=7.5, color=INK)
    reference_line(axis, 50, "chance")
    axis.set_xticks(range(len(runs)), [label for _, label in runs])
    axis.set_ylim(40, 101)
    axis.set_ylabel("Frame-level ROC AUC (%)")
    axis.grid(axis="x", visible=False)
    axis.legend(handles=[Line2D([], [], marker="o", color="none", markerfacecolor=c, markersize=8, label=label)
                         for _, label, c, _ in series], loc="lower left", ncol=3)
    axis.set_title("A9  Score decomposition for every memory model")
    fig.tight_layout()
    save(fig, "score_decomposition")


def fig_sweeps() -> None:
    a4 = read_csv(ABL / "A4.csv")
    e2 = read_csv(ABL / "E2.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True)
    x = [float(r["lambda"]) for r in a4]
    y = [100 * float(r["auc"]) for r in a4]
    axes[0].plot(x, y, color=MEMORY, marker="o", markeredgecolor="white", markeredgewidth=1.6, markersize=8)
    reference_line(axes[0], 0.6, "paper λ = 0.6", orientation="v")
    best = int(np.argmax(y))
    axes[0].annotate(f"{y[best]:.1f}", (x[best], y[best]), xytext=(0, 8), textcoords="offset points",
                     ha="center", fontsize=8.5, weight="semibold")
    axes[0].annotate(f"{y[0]:.1f}", (x[0], y[0]), xytext=(8, 0), textcoords="offset points",
                     va="center", fontsize=8.5)
    axes[0].set_xlabel("PSNR weight λ (0 = distance only)")
    axes[0].set_ylabel("Frame-level ROC AUC (%)")
    axes[0].set_title("A4  Score weight", pad=18)
    for axis, method, parameter, title, xlabel in (
        (axes[1], "gaussian", "sigma", "E2  Gaussian smoothing (offline)", "σ (frames), 0 = none"),
        (axes[2], "ema", "alpha", "E2  EMA smoothing (causal)", "α, 1.0 = none"),
    ):
        rows = [r for r in e2 if r["method"] == method]
        xs = [float(r["value"]) for r in rows]
        ys = [100 * float(r["auc"]) for r in rows]
        axis.plot(xs, ys, color=MEMORY, marker="o", markeredgecolor="white", markeredgewidth=1.6, markersize=8)
        reference_line(axis, ys[0], f"no smoothing {ys[0]:.1f}")
        b = int(np.argmax(ys))
        axis.annotate(f"{ys[b]:.1f}", (xs[b], ys[b]), xytext=(0, 8), textcoords="offset points",
                      ha="center", fontsize=8.5, weight="semibold")
        axis.set_xlabel(xlabel)
        axis.set_title(title, pad=18)
    axes[2].invert_xaxis()
    axes[0].set_ylim(60, 100)
    fig.text(0.5, -0.04, "Ped2 prediction with memory, 2 epochs, seed 2020. All sweeps are evaluated on the "
             "test set (exploratory); the pre-fixed defaults are marked.", ha="center", fontsize=8, color=INK_2)
    fig.tight_layout(w_pad=3)
    save(fig, "score_sweeps")


def fig_policies() -> None:
    """A5 test-time memory update policies and A7 feature distance."""
    rows = read_csv(ABL / "A5.csv")
    names = {"gated_update": "Gated, \u03b3 = 0.01 (paper)", "gamma_0.005": "Gated, \u03b3 = 0.005",
             "gamma_0.02": "Gated, \u03b3 = 0.02", "gamma_inf": "Every frame (no threshold)",
             "no_update": "No test-time update", "reset_per_video": "\u03b3 = 0.01, reset per video"}
    have_a7 = (ABL / "A7.csv").is_file()
    fig, axes = plt.subplots(1, 2 if have_a7 else 1, figsize=(10.5 if have_a7 else 6, 3.6), squeeze=False)
    axis = axes[0, 0]
    for y, r in enumerate(rows):
        v = 100 * float(r["auc"])
        axis.plot([86, v], [y, y], color=GRID, linewidth=3, zorder=1)
        axis.scatter(v, y, s=80, color=MEMORY, edgecolor="white", linewidth=2, zorder=3)
        axis.annotate(f"{v:.2f}", (v, y), xytext=(8, 0), textcoords="offset points", va="center",
                      fontsize=8.5, weight="semibold")
    axis.set_yticks(range(len(rows)), [names[r["setting"]] for r in rows])
    axis.set_xlim(86, 93)
    axis.invert_yaxis()
    axis.grid(axis="y", visible=False)
    axis.set_xlabel("Frame-level ROC AUC (%)")
    axis.set_title("A5  Test-time memory update, Ped2 pred, 20 epochs")
    if have_a7:
        a7 = read_csv(ABL / "A7.csv")
        axis = axes[0, 1]
        labels = []
        for y, r in enumerate(a7):
            for key, color, shift in (("auc", INK, 0.0), ("auc_dist_only", AQUA, 0.0)):
                v = 100 * float(r[key])
                axis.scatter(v, y, s=70, color=color, edgecolor="white", linewidth=2, zorder=3)
                axis.annotate(f"{v:.1f}", (v, y), xytext=(0, 8), textcoords="offset points",
                              ha="center", fontsize=8)
            axis.plot([100 * float(r["auc_dist_only"]), 100 * float(r["auc"])], [y, y],
                      color=GRID, linewidth=3, zorder=1)
            labels.append(f"{r['distance']}\n{r['epochs']} epochs")
        axis.set_yticks(range(len(a7)), labels, fontsize=8)
        axis.invert_yaxis()
        axis.grid(axis="y", visible=False)
        axis.set_xlabel("Frame-level ROC AUC (%)")
        axis.legend(handles=[Line2D([], [], marker="o", color="none", markerfacecolor=INK, markersize=8, label="Fused"),
                             Line2D([], [], marker="o", color="none", markerfacecolor=AQUA, markersize=8,
                                    label="Distance only")], loc="center left", bbox_to_anchor=(0.0, 0.62), ncol=1, fontsize=8, frameon=False)
        axis.set_title("A7  Feature distance D_t: MSE vs L2")
    fig.tight_layout(w_pad=3)
    save(fig, "update_policy_distance")


def fig_e1() -> None:
    rows = read_csv(ABL / "E1.csv")
    sweep_path = ABL / "E1_sweep.csv"
    have_sweep = sweep_path.is_file()
    fig, axes = plt.subplots(1, 2 if have_sweep else 1, figsize=(11 if have_sweep else 5.5, 3.6),
                             squeeze=False, gridspec_kw={"width_ratios": [1, 1.25]} if have_sweep else None)
    axis = axes[0, 0]
    names = {"global": "Global (paper)", "local": "Local: worst patch + top-10 %", "mixed": "Mixed (average)"}
    base = 100 * float(rows[0]["auc"])
    for y, r in enumerate(rows):
        v = 100 * float(r["auc"])
        color = PAPER if r["score_mode"] == "global" else MEMORY
        axis.plot([88, v], [y, y], color=GRID, linewidth=3, zorder=1)
        axis.scatter(v, y, s=80, color=color, edgecolor="white", linewidth=2, zorder=3)
        delta = "" if r["score_mode"] == "global" else f"  ({v - base:+.1f})"
        axis.annotate(f"{v:.1f}{delta}", (v, y), xytext=(8, 0), textcoords="offset points",
                      va="center", fontsize=8.5, weight="semibold")
    axis.set_yticks(range(len(rows)), [names[r["score_mode"]] for r in rows])
    axis.invert_yaxis()
    axis.set_xlim(88, 96)
    axis.grid(axis="y", visible=False)
    axis.set_xlabel("Frame-level ROC AUC (%)")
    axis.set_title("E1  Spatial scoring, pre-fixed defaults")
    if have_sweep:
        sweep = [r for r in read_csv(sweep_path) if r["run_name"] == "ped2_pred_mem_e20_s2020"]
        patches = sorted({int(r["patch"]) for r in sweep})
        fractions = sorted({float(r["topk_fraction"]) for r in sweep}, reverse=True)
        grid = np.zeros((len(patches), len(fractions)))
        for r in sweep:
            grid[patches.index(int(r["patch"])), fractions.index(float(r["topk_fraction"]))] = 100 * float(r["auc"])
        axis = axes[0, 1]
        cmap = plt.get_cmap("Blues")
        low, high = grid.min() - 1, grid.max()
        axis.imshow(grid, cmap=cmap, vmin=low, vmax=high, aspect="auto")
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                r, g, b, _ = cmap((grid[i, j] - low) / (high - low))
                ink = INK if 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.55 else "white"
                weight = "bold" if (patches[i] == 32 and fractions[j] == 0.1) else "normal"
                axis.text(j, i, f"{grid[i, j]:.1f}", ha="center", va="center", fontsize=8.5,
                          color=ink, weight=weight)
        if 32 in patches and 0.1 in fractions:
            i, j = patches.index(32), fractions.index(0.1)
            axis.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor=INK, linewidth=1.6))
        axis.set_xticks(range(len(fractions)), [f"{f:g}" for f in fractions])
        axis.set_yticks(range(len(patches)), [("256 (whole frame)" if p == 256 else str(p)) for p in patches])
        axis.set_xlabel("Top-k fraction of the 32×32 distance map")
        axis.set_ylabel("Patch size (px)")
        axis.grid(False)
        for spine in axis.spines.values():
            spine.set_visible(False)
        axis.set_title("E1 sweep, local mode (test-set sweep; box = default)")
    fig.tight_layout(w_pad=3)
    save(fig, "spatial_scoring")


def fig_ensemble() -> None:
    rows = read_csv(ABL / "E12.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.2), sharex=True)
    for axis, dataset in zip(axes, ("ped2", "avenue")):
        labels = []
        y = 0
        for memory in ("mem", "nomem"):
            color = MEMORY if memory == "mem" else NO_MEMORY
            pred = 100 * metrics(f"{dataset}_pred_{memory}_e2_s2020")["auc"]
            recon = 100 * metrics(f"{dataset}_recon_{memory}_e2_s2020")["auc"]
            ens = {float(r["prediction_weight"]): 100 * float(r["auc"]) for r in rows
                   if r["dataset"] == dataset and r["memory"] == memory}
            entries = [("Prediction only", pred, "o"), ("Reconstruction only", recon, "s"),
                       ("Ensemble 0.5 / 0.5", ens[0.5], "D"), ("Ensemble 0.7 / 0.3", ens[0.7], "D")]
            for name, value, marker in entries:
                axis.scatter(value, y, s=60, color=color, marker=marker, edgecolor="white", linewidth=1.6, zorder=3)
                axis.annotate(f"{value:.1f}", (value, y), xytext=(8, 0), textcoords="offset points",
                              va="center", fontsize=8)
                labels.append(f"{'Memory' if memory == 'mem' else 'No memory'} · {name}")
                y += 1
            y += 0.6
        positions = [i + (0.6 if i >= 4 else 0) for i in range(8)]
        axis.set_yticks(positions, labels, fontsize=8)
        axis.invert_yaxis()
        axis.grid(axis="y", visible=False)
        axis.set_title("UCSD Ped2" if dataset == "ped2" else "CUHK Avenue")
        axis.set_xlabel("Frame-level ROC AUC (%)")
    axes[0].set_xlim(78, 97)
    fig.tight_layout(w_pad=2)
    save(fig, "ensemble")


def fig_robustness() -> None:
    rows = read_csv(ABL / "E4.csv")
    clean = {True: 100 * metrics("ped2_pred_mem_e20_s2020")["auc"],
             False: 100 * metrics("ped2_pred_nomem_e20_s2020")["auc"]}
    conditions = []
    for r in rows:
        key = (r["condition"], r["level"])
        if key not in conditions:
            conditions.append(key)
    names = {"noise": "Gaussian noise σ = {}", "brightness": "Brightness × {}",
             "blur": "Gaussian blur k = {}", "jpeg": "JPEG quality {}"}
    fig, axis = plt.subplots(figsize=(8.5, 3.6))
    for y, (condition, level) in enumerate(conditions):
        for memory, color, shift in ((True, MEMORY, -0.15), (False, NO_MEMORY, 0.15)):
            run = f"ped2_pred_{'mem' if memory else 'nomem'}_e20_s2020"
            value = 100 * float(next(r["auc"] for r in rows if r["condition"] == condition
                                     and r["level"] == level and r["run"] == run))
            axis.annotate("", xy=(value, y + shift), xytext=(clean[memory], y + shift),
                          arrowprops={"arrowstyle": "-|>", "color": color, "linewidth": 1.6,
                                      "shrinkA": 0, "shrinkB": 3})
            axis.scatter(clean[memory], y + shift, s=30, color="white", edgecolor=color, linewidth=1.6, zorder=3)
            delta = value - clean[memory]
            anchor = max(value, clean[memory]) if delta >= 0 else value
            axis.annotate(f"{delta:+.1f}", (anchor, y + shift), xytext=(8 if delta >= 0 else -6, 0),
                          textcoords="offset points", ha="left" if delta >= 0 else "right",
                          va="center", fontsize=8, color=INK)
    axis.set_yticks(range(len(conditions)), [names[c].format(lv) for c, lv in conditions])
    axis.invert_yaxis()
    axis.set_xlim(84, 96)
    axis.grid(axis="y", visible=False)
    axis.set_xlabel("Frame-level ROC AUC (%), arrow = clean → corrupted")
    axis.legend(handles=[Line2D([], [], color=MEMORY, label=f"Memory (clean {clean[True]:.1f})"),
                         Line2D([], [], color=NO_MEMORY, label=f"No memory (clean {clean[False]:.1f})")],
                loc="lower left")
    axis.set_title("E4  Robustness to camera corruptions, Ped2 prediction, 20 epochs")
    fig.tight_layout()
    save(fig, "robustness")


def fig_online() -> None:
    """Brief 11.1: offline min-max AUC versus the causal calibrated score."""
    price = read_csv(RESULTS / "analysis" / "online_price.csv")
    keys = [("auc_offline_minmax", "Offline: per-video min-max (paper)"),
            ("auc_offline_minmax_ema", "Offline + causal EMA"),
            ("auc_online_calibrated", "Online: fixed normal-footage calibration"),
            ("auc_online_calibrated_ema", "Online + EMA (deployed pipeline)")]
    fig, axis = plt.subplots(figsize=(8.2, 3.3))
    colors = {"ped2": MEMORY, "avenue": AQUA}
    names = {"ped2": "Ped2 pred, memory, 20 ep", "avenue": "Avenue pred, memory, 2 ep"}
    for j, row in enumerate(price):
        offset = (j - 0.5) * 0.32
        for i, (key, _) in enumerate(keys):
            v = 100 * float(row[key])
            axis.scatter(v, i + offset, s=64, color=colors[row["dataset"]], edgecolor="white",
                         linewidth=1.8, zorder=3)
            axis.annotate(f"{v:.1f}", (v, i + offset), xytext=(7, 0), textcoords="offset points",
                          va="center", fontsize=8)
    axis.set_yticks(range(len(keys)), [label for _, label in keys])
    axis.invert_yaxis()
    axis.set_xlim(80, 96)
    axis.grid(axis="y", visible=False)
    axis.set_xlabel("Frame-level ROC AUC (%)")
    axis.legend(handles=[Line2D([], [], marker="o", color="none", markerfacecolor=colors[r["dataset"]],
                                markersize=8, label=names[r["dataset"]]) for r in price],
                loc="upper center", bbox_to_anchor=(0.35, 1.2), ncol=2)
    fig.tight_layout()
    save(fig, "online_price")


def fig_operating_curve() -> None:
    """Brief 11.4: recall and false alarms versus a normal-only threshold."""
    curve = read_csv(RESULTS / "analysis" / "operating_curve.csv")
    styles = {0.3: (0, (1, 1.5)), 0.5: "-", 1.0: (0, (5, 2))}
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 5.2), sharex=True,
                             gridspec_kw={"height_ratios": [1.6, 1]})
    for col, (dataset, title, color) in enumerate((("ped2", "UCSD Ped2", MEMORY),
                                                   ("avenue", "CUHK Avenue", AQUA))):
        rows = [r for r in curve if r["dataset"] == dataset]
        percentiles = sorted({float(r["threshold_percentile"]) for r in rows})
        for seconds, style in styles.items():
            sub = sorted((r for r in rows if float(r["persistence_seconds"]) == seconds),
                         key=lambda r: float(r["threshold_percentile"]))
            x = range(len(sub))
            axes[0, col].plot(x, [100 * float(r["event_recall"]) for r in sub], color=color,
                              linestyle=style, marker="o", markersize=5, markeredgecolor="white",
                              label=f"persistence {seconds:g} s ({sub[0]['persistence_frames']} frames)")
            axes[1, col].plot(x, [int(r["false_alarms"]) for r in sub], color=color, linestyle=style,
                              marker="o", markersize=5, markeredgecolor="white")
        default = percentiles.index(99.5)
        for row_axis in axes[:, col]:
            row_axis.axvline(default, color=PAPER, linestyle=(0, (6, 4)), linewidth=1.3, zorder=1)
        axes[0, col].text(default - 0.08, 103, "deployed default", ha="right", fontsize=8, color=INK_2)
        events = int(rows[0]["events"])
        hours = float(rows[0]["normal_hours"])
        axes[0, col].set_title(f"{title}: {events} abnormal events", pad=16)
        axes[0, col].set_ylim(-3, 108)
        axes[0, col].set_ylabel("Event recall (%)")
        axes[0, col].legend(loc="center right", fontsize=7.5, handlelength=3.2, numpoints=1)
        axes[1, col].set_ylabel("False alarms (count)")
        axes[1, col].set_ylim(-0.4, max(4, max(int(r["false_alarms"]) for r in rows) + 2))
        axes[1, col].set_xticks(range(len(percentiles)), [f"P{p:g}" for p in percentiles])
        axes[1, col].set_xlabel(f"Threshold = percentile of normal training scores "
                                f"({hours * 3600:.0f} s of normal test footage)")
    fig.tight_layout(h_pad=1.2, w_pad=2.5)
    save(fig, "operating_curve")


def fig_speed() -> None:
    path = RESULTS / "analysis" / "speed_table.csv"
    if not path.is_file():
        print("skip speed figure: results/analysis/speed_table.csv not found")
        return
    rows = read_csv(path)
    fig, axis = plt.subplots(figsize=(9, 0.42 * len(rows) + 1.3))
    for y, r in enumerate(rows):
        fps = float(r["fps"])
        color = MEMORY if r["use_memory"] == "True" else NO_MEMORY
        axis.barh(y, fps, height=0.55, color=color, zorder=2)
        axis.annotate(f"{fps:.1f} fps  ·  {float(r['ms_per_frame']):.1f} ms", (fps, y), xytext=(5, 0),
                      textcoords="offset points", va="center", fontsize=8)
    reference_line(axis, 15, "real-time target 15 fps", orientation="v")
    labels = [r["setting"].replace(", memory", "").replace(", no memory", "") +
              ("  [CPU]" if "GPU" not in r["device_name"] else "") for r in rows]
    axis.set_yticks(range(len(rows)), labels, fontsize=8.5)
    axis.invert_yaxis()
    axis.set_xscale("log")
    axis.set_xlim(0.5, 600)
    axis.set_xticks([1, 3, 10, 30, 100, 300], ["1", "3", "10", "30", "100", "300"])
    axis.grid(axis="y", visible=False)
    gpu = next(r["device_name"] for r in rows if "GPU" in r["device_name"])
    axis.set_xlabel(f"Frames per second, batch 1, log scale  ·  GPU rows: {gpu.replace('NVIDIA GeForce ', '')}")
    axis.legend(handles=[Patch(color=MEMORY, label="Memory model"), Patch(color=NO_MEMORY, label="No-memory model")],
                loc="lower right")
    axis.set_title("E9  Inference speed on one laptop", pad=18)
    fig.tight_layout()
    save(fig, "speed")


def fig_dataset() -> None:
    """Label 'barcode' of every test video and per-dataset composition."""
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.2), gridspec_kw={"height_ratios": [12, 21]})
    for axis, dataset, title in ((axes[0], "ped2", "UCSD Ped2 test set"),
                                 (axes[1], "avenue", "CUHK Avenue test set")):
        summary = read_csv(Path("reports/generated/eda") / dataset / "video_summary.csv")
        test = [r for r in summary if r["split"] == "testing"]
        labels = np.load(Path("data") / f"frame_labels_{dataset}.npy").reshape(-1)
        start = 0
        for y, r in enumerate(test):
            n = int(r["frames"])
            local = labels[start : start + n]
            start += n
            axis.barh(y, n, height=0.62, color=WASH, zorder=1)
            idx = np.flatnonzero(np.diff(np.concatenate([[0], local, [0]])))
            for a, b in zip(idx[::2], idx[1::2]):
                axis.barh(y, b - a, left=a, height=0.62, color=MEMORY, zorder=2)
        axis.set_yticks(range(len(test)), [r["video"] for r in test], fontsize=7.5)
        axis.invert_yaxis()
        axis.grid(axis="y", visible=False)
        share = labels.mean()
        axis.set_title(f"{title}: {len(test)} videos, {len(labels):,} frames, "
                       f"{100 * share:.0f} % labelled abnormal")
        axis.set_ylabel("Video")
    axes[1].set_xlabel("Frame index")
    fig.legend(handles=[Patch(color=MEMORY, label="Abnormal (ground truth)"), Patch(color=WASH, label="Normal")],
               loc="upper right", ncol=2, bbox_to_anchor=(0.99, 1.0))
    fig.tight_layout()
    save(fig, "dataset_labels")


FIGURES: dict[str, Callable[[], None]] = {
    "headline": fig_headline,
    "memory_effect": fig_memory_effect,
    "epochs": fig_epochs,
    "training": fig_training,
    "roc": fig_roc,
    "timelines": fig_timelines,
    "heatmap": fig_per_video_heatmap,
    "decomposition": fig_decomposition,
    "sweeps": fig_sweeps,
    "policies": fig_policies,
    "e1": fig_e1,
    "ensemble": fig_ensemble,
    "robustness": fig_robustness,
    "online": fig_online,
    "operating": fig_operating_curve,
    "speed": fig_speed,
    "dataset": fig_dataset,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="*", choices=sorted(FIGURES), default=None)
    args = parser.parse_args()
    apply_style()
    for name in args.only or FIGURES:
        FIGURES[name]()
        print(f"figure: {name}")


if __name__ == "__main__":
    main()
