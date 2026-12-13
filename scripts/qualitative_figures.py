"""Qualitative figures: localisation overlays, failure cases and memory space (E3).

All frame choices follow fixed rules decided before looking at the pictures:

* Detections: in each of the first four Ped2 test videos that contain both
  classes, the abnormal frame with the highest saved anomaly score.
* Failure cases: the three highest-scoring normal frames (false-alarm risk)
  and the three lowest-scoring abnormal frames (misses), over the whole test set.
* Query space: every 6th scored frame of every test video; at most 4,000
  queries per class are drawn at random with seed 2020.

The network runs with the memory exactly as saved in the checkpoint (no
test-time update), so the maps show what the trained memory encodes.
Scores used for selection come from the saved ``scores.npz`` of the same run.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import ListedColormap

from src.data.dataset import WindowDataset, list_frames, list_videos
from src.models.mnad import MNAD, load_model
from src.viz.memory_viz import item_similarity
from src.viz.style import INK, INK_2, MEMORY, NO_MEMORY, apply_style, save

ITEM_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac",
               "#008a17", "#6a4ce2", "#ec4647", "#8a8a8a", "#0e3d7e"]


@torch.no_grad()
def analyse_window(model: MNAD, window: torch.Tensor, device: torch.device) -> dict[str, np.ndarray]:
    x = window.unsqueeze(0).to(device)
    inputs, target = x[:, :12], x[:, 12:]
    out = model(inputs, update_memory=False)
    error = (((out["out"] + 1) / 2 - (target + 1) / 2) ** 2).mean(dim=1)[0]
    queries = out["qf"]
    sims = queries @ model.memory.items.t()
    return {
        "frame": ((target[0].permute(1, 2, 0).cpu().numpy() + 1) / 2).clip(0, 1),
        "error": error.cpu().numpy(),
        "dist": out["dist_map"][0].cpu().numpy(),
        "assign": sims.argmax(dim=1).reshape(32, 32).cpu().numpy(),
        "queries": queries.cpu().numpy(),
    }


def _overlay(axis, frame, heat, cmap="magma", alpha=0.55):
    axis.imshow(frame)
    up = cv2.resize(heat.astype(np.float32), frame.shape[1::-1], interpolation=cv2.INTER_CUBIC)
    lo, hi = np.percentile(up, 1), np.percentile(up, 99.5)
    axis.imshow((up - lo) / (hi - lo + 1e-12), cmap=cmap, alpha=alpha, vmin=0, vmax=1)
    axis.set_xticks([])
    axis.set_yticks([])


def _frame_table(archive, labels, names, lengths):
    rows, start = [], 0
    for name, length in zip(names, lengths):
        scores = archive[f"{name}__score"]
        local = labels[start + 4 : start + length]
        start += length
        rows.extend((float(scores[i]), name, i, int(local[i])) for i in range(len(scores)))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="ped2_pred_mem_e2_s2020")
    parser.add_argument("--checkpoint", default="checkpoints/ped2_pred_mem_e2_s2020/best.pt")
    parser.add_argument("--long-checkpoint", default="checkpoints/ped2_pred_mem_e20_s2020/epoch_20.pt")
    parser.add_argument("--dataset-root", type=Path, default=Path("dataset"))
    args = parser.parse_args()
    apply_style()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_model(args.checkpoint, device)
    test_dir = args.dataset_root / "ped2" / "testing" / "frames"
    names = list_videos(test_dir)
    lengths = [len(list_frames(test_dir / n)) for n in names]
    labels = np.load("data/frame_labels_ped2.npy").reshape(-1)
    archive = np.load(Path("results") / args.run / "scores.npz")
    table = _frame_table(archive, labels, names, lengths)
    datasets = {n: WindowDataset(test_dir, 5, 256, videos=[n]) for n in names}

    # ---------------------------------------------------------- detections
    both = [n for n in names if len({r[3] for r in table if r[1] == n}) == 2][:4]
    picks = [max((r for r in table if r[1] == n and r[3] == 1), key=lambda r: r[0]) for n in both]
    fig, axes = plt.subplots(len(picks), 4, figsize=(10.5, 2.75 * len(picks)))
    for row, (score, name, idx, _) in enumerate(picks):
        a = analyse_window(model, datasets[name][idx], device)
        axes[row, 0].imshow(a["frame"])
        axes[row, 0].set_xticks([])
        axes[row, 0].set_yticks([])
        _overlay(axes[row, 1], a["frame"], a["error"])
        _overlay(axes[row, 2], a["frame"], a["dist"], cmap="viridis")
        axes[row, 3].imshow(a["frame"])
        axes[row, 3].imshow(cv2.resize(a["assign"].astype(np.uint8), (256, 256), interpolation=cv2.INTER_NEAREST),
                            cmap=ListedColormap(ITEM_COLORS[: model.memory.num_items]), alpha=0.5,
                            vmin=-0.5, vmax=model.memory.num_items - 0.5, interpolation="nearest")
        axes[row, 3].set_xticks([])
        axes[row, 3].set_yticks([])
        axes[row, 0].set_ylabel(f"video {name}, frame {idx + 4}\nscore {score:.2f}", fontsize=8.5, color=INK)
    for col, title in enumerate(("Target frame (abnormal)", "Prediction error", "Memory distance map",
                                 "Nearest memory item")):
        axes[0, col].set_title(title, fontsize=9.5, loc="center")
    for axis in axes.flat:
        axis.grid(False)
    fig.tight_layout(h_pad=0.6, w_pad=0.4)
    save(fig, "localisation_maps")

    # ------------------------------------------------------- failure cases
    normals = sorted((r for r in table if r[3] == 0), key=lambda r: -r[0])[:3]
    misses = sorted((r for r in table if r[3] == 1), key=lambda r: r[0])[:3]
    fig, axes = plt.subplots(2, 6, figsize=(12.5, 4.6))
    for col, (score, name, idx, label) in enumerate(normals + misses):
        a = analyse_window(model, datasets[name][idx], device)
        axes[0, col].imshow(a["frame"])
        _overlay(axes[1, col], a["frame"], a["error"])
        kind = "false-alarm risk" if label == 0 else "missed anomaly"
        axes[0, col].set_title(f"{kind}\nvideo {name}, frame {idx + 4}, score {score:.2f}",
                               fontsize=8, loc="center", color=NO_MEMORY if label == 0 else MEMORY)
        for axis in axes[:, col]:
            axis.set_xticks([])
            axis.set_yticks([])
            axis.grid(False)
    axes[0, 0].set_ylabel("Frame", fontsize=9)
    axes[1, 0].set_ylabel("Prediction error", fontsize=9)
    fig.tight_layout(w_pad=0.3, h_pad=0.4)
    save(fig, "failure_cases")

    # ------------------------------------------------------- query space
    rng = np.random.default_rng(2020)
    normal_q, abnormal_q, usage = [], [], {0: np.zeros(model.memory.num_items), 1: np.zeros(model.memory.num_items)}
    for score, name, idx, label in table[::6]:
        a = analyse_window(model, datasets[name][idx], device)
        q = a["queries"]
        sample = q[rng.choice(len(q), 32, replace=False)]
        (abnormal_q if label else normal_q).append(sample)
        usage[label] += np.bincount(a["assign"].ravel(), minlength=model.memory.num_items)
    normal_q, abnormal_q = np.concatenate(normal_q), np.concatenate(abnormal_q)
    normal_q = normal_q[rng.choice(len(normal_q), min(4000, len(normal_q)), replace=False)]
    abnormal_q = abnormal_q[rng.choice(len(abnormal_q), min(4000, len(abnormal_q)), replace=False)]
    items = model.memory.items.cpu().numpy()
    long_model, _ = load_model(args.long_checkpoint, device)
    # Cosine distance of every sampled query to its nearest item (queries and
    # items are unit vectors). A PCA was tried first and is not shown: the
    # queries sit almost exactly on two items, so one component explains ~100 %.
    near_n = 1.0 - (normal_q @ items.T).max(axis=1)
    near_a = 1.0 - (abnormal_q @ items.T).max(axis=1)
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.7), gridspec_kw={"width_ratios": [1.25, 1.05, 1, 1]})
    floor = max(1e-9, float(min(near_n.min(), near_a.min())))
    bins = np.logspace(np.log10(floor), np.log10(max(near_n.max(), near_a.max())), 40)
    # Step outlines with per-class percentage weights: the two classes have very
    # different sample counts, and outlines stay readable where they overlap.
    axes[0].hist(near_n, bins=bins, color=MEMORY, histtype="step", linewidth=2.0,
                 weights=np.full(near_n.shape, 100.0 / near_n.size),
                 label=f"normal frames (median {np.median(near_n):.1e})")
    axes[0].hist(near_a, bins=bins, color=NO_MEMORY, histtype="step", linewidth=2.0, linestyle="--",
                 weights=np.full(near_a.shape, 100.0 / near_a.size),
                 label=f"abnormal frames (median {np.median(near_a):.1e})")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("1 - cosine(query, nearest item), log scale")
    axes[0].set_ylabel("Share of query positions (%)")
    axes[0].set_title("How close queries sit to their prototype")
    axes[0].legend(fontsize=7.5, loc="upper right", handlelength=2.4)
    Path("results/analysis").mkdir(parents=True, exist_ok=True)
    np.savez_compressed("results/analysis/memory_query_distances.npz", normal=near_n, abnormal=near_a)

    x = np.arange(model.memory.num_items)
    for label, color, shift, name in ((0, MEMORY, -0.2, "normal frames"), (1, NO_MEMORY, 0.2, "abnormal frames")):
        share = usage[label] / usage[label].sum()
        axes[1].bar(x + shift, 100 * share, width=0.38, color=color, label=name, zorder=2)
    axes[1].set_xticks(x)
    axes[1].set_xlabel("Memory item")
    axes[1].set_ylabel("Share of query positions (%)")
    axes[1].set_title("Item usage (nearest item)")
    axes[1].legend(fontsize=7.5)
    axes[1].grid(axis="x", visible=False)

    off_diagonal_means = {}
    for key, axis, m, title in (("2_epochs", axes[2], model, "Item similarity, 2 epochs"),
                                ("20_epochs", axes[3], long_model, "Item similarity, 20 epochs")):
        sim = item_similarity(m)
        axis.imshow(sim, cmap="RdBu_r", vmin=-1, vmax=1)
        off = sim[~np.eye(len(sim), dtype=bool)]
        off_diagonal_means[key] = float(off.mean())
        axis.set_title(f"{title}\nmean off-diagonal cos = {off.mean():.2f}", fontsize=9.5)
        axis.set_xticks(x)
        axis.set_yticks(x)
        axis.tick_params(labelsize=7)
        axis.grid(False)
        for spine in axis.spines.values():
            spine.set_visible(False)
    fig.text(0.995, 0.01, "cosine similarity: blue = -1, white = 0, red = +1", ha="right", fontsize=7.5, color=INK_2)
    fig.tight_layout(w_pad=2)
    save(fig, "memory_space")
    stats = {
        "run": args.run,
        "median_nearest_item_distance_normal": float(np.median(near_n)),
        "median_nearest_item_distance_abnormal": float(np.median(near_a)),
        "items_used_2_epochs": int((usage[0] + usage[1] > 0).sum()),
        "num_items": int(model.memory.num_items),
        "usage_percent_normal": (100 * usage[0] / usage[0].sum()).round(2).tolist(),
        "usage_percent_abnormal": (100 * usage[1] / usage[1].sum()).round(2).tolist(),
        "mean_off_diagonal_cosine": off_diagonal_means,
    }
    Path("results/analysis/memory_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
