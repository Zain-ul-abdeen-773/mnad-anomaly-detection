"""E3: what did the memory learn? (brief Section 10.5), and how the A2/A3/A6 models use it.

``core`` (the headline Ped2 prediction-with-memory model, 2 epochs):

* item assignment overlaid on six normal test frames (a fixed rule: evenly spaced
  normal frames), one colour per item that is used, with its share;
* attention grid: the read weights of every item for one abnormal frame, on one
  common colour scale, so a near-uniform read is visible as such;
* query space: about 5,000 queries from normal frames and about 5,000 from inside
  the ground-truth abnormal regions (Ped2 pixel masks pooled to the 32 x 32 query
  grid), together with the items, in PCA and t-SNE.

``ablations`` (after the retraining ablations): for every memory model of A2, A3
and A6, item usage (share of query positions per item), how many items are used
(share above 1 %), the usage entropy in bits, and the mean off-diagonal cosine
similarity of the items.

Figures go to ``report/figures``; numbers to ``results/analysis/memory_*``.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.manifold import TSNE  # noqa: E402

from scripts.localisation_eval import FRAMES, gt_mask  # noqa: E402
from src.data.dataset import WindowDataset, list_frames, list_videos  # noqa: E402
from src.models.mnad import load_model  # noqa: E402
from src.viz.style import INK, INK_2, MEMORY, PAPER, VIOLET, apply_style, save  # noqa: E402

CHECKPOINT = Path("checkpoints/ped2_pred_mem_e2_s2020/last.pt")
OUT = Path("results/analysis")
# Categorical slots for the used items, in fixed order (most used first); unused items are grey.
ITEM_COLOURS = [MEMORY, "#f47230", "#00b894", VIOLET, "#e3a21a", "#d6336c", "#2f9e44", "#7a5c3e"]
ABLATION_MODELS = {
    "A2 M=5": "ped2_pred_mem_m5_s2020", "A2 M=10 (paper)": "ped2_pred_mem_e2_s2020",
    "A2 M=20": "ped2_pred_mem_m20_s2020", "A2 M=50": "ped2_pred_mem_m50_s2020",
    "A3 lambda=0": "ped2_pred_mem_lam0_s2020", "A3 lambda=0.01": "ped2_pred_mem_lam001_s2020",
    "A3 lambda=0.1 (paper)": "ped2_pred_mem_e2_s2020", "A3 lambda=1": "ped2_pred_mem_lam1_s2020",
    "A6 tau=0.1": "ped2_pred_mem_tau01_s2020", "A6 tau=0.5": "ped2_pred_mem_tau05_s2020",
    "A6 tau=1 (paper)": "ped2_pred_mem_e2_s2020",
}


def frame_table() -> list[tuple[str, int, int]]:
    """(video, frame index, label) for every scored Ped2 test frame."""
    labels = np.load("data/frame_labels_ped2.npy").reshape(-1)
    rows, start = [], 0
    for video in list_videos(FRAMES):
        length = len(list_frames(FRAMES / video))
        rows += [(video, frame, int(labels[start + frame])) for frame in range(4, length)]
        start += length
    return rows


class Probe:
    """Runs one model on chosen frames and returns queries, similarities and the read weights."""

    def __init__(self, checkpoint: Path, device: torch.device) -> None:
        self.model, _ = load_model(checkpoint, device)
        self.model.eval()
        self.device = device
        self.datasets: dict[str, WindowDataset] = {}

    @torch.no_grad()
    def __call__(self, video: str, frame: int) -> dict[str, np.ndarray]:
        if video not in self.datasets:
            self.datasets[video] = WindowDataset(FRAMES, 5, 256, videos=[video])
        window = self.datasets[video][frame - 4].unsqueeze(0).to(self.device)
        features, _ = self.model.encoder(window[:, :12])
        memory = self.model.memory
        queries = memory.flatten(features.float())
        similarity = queries @ memory.items.t()
        weights = F.softmax(similarity / memory.temperature, dim=1)
        return {"queries": queries.cpu().numpy(), "similarity": similarity.cpu().numpy(),
                "weights": weights.cpu().numpy(),
                "frame": ((window[0, 12:].permute(1, 2, 0).cpu().numpy() + 1) / 2).clip(0, 1)}


def evenly(items: list, count: int) -> list:
    return [items[int(i)] for i in np.linspace(0, len(items) - 1, count)]


def core(device: torch.device) -> None:
    probe = Probe(CHECKPOINT, device)
    items = probe.model.memory.items.cpu().numpy()
    table = frame_table()
    normal = [(v, f) for v, f, y in table if y == 0]
    abnormal = [(v, f) for v, f, y in table if y == 1]

    # Usage over a fixed sample, to order and colour the items.
    sample = evenly(normal, 120)
    usage = np.zeros(len(items))
    for video, frame in sample:
        usage += np.bincount(probe(video, frame)["similarity"].argmax(1), minlength=len(items))
    usage /= usage.sum()
    order = list(np.argsort(-usage))
    used = [i for i in order if usage[i] > 0.01]
    colour = {item: ITEM_COLOURS[rank] for rank, item in enumerate(used[:len(ITEM_COLOURS)])}

    # 1. Assignment overlays on six normal frames.
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.6))
    for axis, (video, frame) in zip(axes.flat, evenly(normal, 6)):
        result = probe(video, frame)
        assign = result["similarity"].argmax(1).reshape(32, 32)
        rgb = np.zeros((32, 32, 3))
        for item in range(len(items)):
            rgb[assign == item] = matplotlib.colors.to_rgb(colour.get(item, PAPER))
        overlay = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_NEAREST)
        axis.imshow(result["frame"])
        axis.imshow(overlay, alpha=0.45)
        axis.set_title(f"video {video}, frame {frame}", fontsize=8.5)
        axis.set_xticks([])
        axis.set_yticks([])
    handles = [Patch(color=colour[i], label=f"item {i}: {100 * usage[i]:.0f} %") for i in used[:len(ITEM_COLOURS)]]
    handles.append(Patch(color=PAPER, label=f"other {len(items) - len(used)} items: "
                                            f"{100 * usage[[i for i in range(len(items)) if i not in used]].sum():.1f} %"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=8, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Nearest memory item at each of the 32 x 32 query positions, six normal Ped2 frames", fontsize=10)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, "memory_assignment")

    # 2. Attention grid for one abnormal frame (the abnormal frame with the highest mask area, fixed rule).
    areas = [(gt_mask(v, f, (240, 360)).mean(), v, f) for v, f in evenly(abnormal, 60)]
    _, video, frame = max(areas)
    attention_frame = [video, int(frame)]
    result = probe(video, frame)
    weights = result["weights"]
    fig, axes = plt.subplots(2, 6, figsize=(13, 4.6))
    axes[0, 0].imshow(result["frame"])
    axes[0, 0].set_title(f"video {video}, frame {frame}", fontsize=8)
    low, high = float(weights.min()), float(weights.max())
    for slot, item in enumerate(order):
        axis = axes.flat[slot + 1]
        image = axis.imshow(weights[:, item].reshape(32, 32), cmap="Blues", vmin=low, vmax=high)
        axis.set_title(f"item {item}: mean {weights[:, item].mean():.3f}", fontsize=8)
    for axis in axes.flat:
        axis.set_xticks([])
        axis.set_yticks([])
    for axis in axes.flat[len(order) + 1:]:
        axis.axis("off")
    fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.8, label="read weight (softmax, tau = 1)")
    fig.suptitle(f"Read weight of every item: between {low:.3f} and {high:.3f}, against a uniform 1/M = "
                 f"{1 / len(items):.3f}", fontsize=10, x=0.45)
    save(fig, "memory_attention")

    # 3. Query space, position-matched: queries inside the ground-truth abnormal regions against
    #    queries at the SAME grid positions in normal frames (same video if it has normal frames).
    rng = np.random.default_rng(2020)
    normal_by_video: dict[str, list[int]] = {}
    for v, f in normal:
        normal_by_video.setdefault(v, []).append(f)
    all_normal = [(v, f) for v, f in normal]
    abnormal_q, normal_q, positions = [], [], []
    for video, frame in evenly(abnormal, 400):
        mask = cv2.resize(gt_mask(video, frame, (240, 360)).astype(np.float32), (32, 32), interpolation=cv2.INTER_AREA)
        inside = np.flatnonzero(mask.reshape(-1) >= 0.5)
        if not inside.size:
            continue
        if video in normal_by_video:
            candidates = normal_by_video[video]
            control = (video, min(candidates, key=lambda f: abs(f - frame)))
        else:
            control = all_normal[int(rng.integers(len(all_normal)))]
        abnormal_q.append(probe(video, frame)["queries"][inside])
        normal_q.append(probe(*control)["queries"][inside])
        positions.append(inside)
    abnormal_q = np.concatenate(abnormal_q)
    normal_q = np.concatenate(normal_q)
    keep = rng.choice(len(abnormal_q), min(5000, len(abnormal_q)), replace=False)
    abnormal_q, normal_q = abnormal_q[keep], normal_q[keep]
    gap_normal = 1 - (normal_q @ items.T).max(1)
    gap_abnormal = 1 - (abnormal_q @ items.T).max(1)

    # Linear probe: can the 512-d queries tell abnormal regions from position-matched normal ones,
    # and how well does the memory's own signal (distance to the nearest item) do on the same queries?
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import cross_val_predict
    features = np.concatenate([normal_q, abnormal_q])
    target = np.r_[np.zeros(len(normal_q)), np.ones(len(abnormal_q))]
    probe_scores = cross_val_predict(LogisticRegression(max_iter=2000, C=1.0), features, target, cv=5,
                                     method="predict_proba")[:, 1]
    probe_auc = float(roc_auc_score(target, probe_scores))
    memory_auc = float(roc_auc_score(target, np.r_[gap_normal, gap_abnormal]))
    stats = {"pairs": len(normal_q), "control": "same grid positions, nearest normal frame of the same video",
             "mean_one_minus_cos_normal": float(gap_normal.mean()),
             "mean_one_minus_cos_abnormal_region": float(gap_abnormal.mean()),
             "linear_probe_auc_5fold": probe_auc, "nearest_item_distance_auc": memory_auc,
             "items_used_over_1pct": len(used), "usage": [float(u) for u in usage],
             "attention_min": low, "attention_max": high, "attention_frame": attention_frame}
    (OUT / "memory_query_space.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    nearest = np.concatenate([normal_q, abnormal_q]) @ items.T
    residual = features - items[nearest.argmax(1)]
    pca = PCA(n_components=2, random_state=2020).fit(residual)
    projected = pca.transform(residual)
    sub = rng.choice(len(normal_q), 2000, replace=False)
    tsne = TSNE(n_components=2, random_state=2020, init="pca", perplexity=40).fit_transform(
        np.concatenate([normal_q[sub], abnormal_q[sub]]))
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3), gridspec_kw={"width_ratios": [1, 1, 0.9]})
    n = len(normal_q)
    for axis, points, count, title in (
            (axes[0], projected, n, f"PCA of query minus nearest item ({100 * pca.explained_variance_ratio_.sum():.0f} % of variance)"),
            (axes[1], tsne, len(sub), "t-SNE of the queries (2,000 + 2,000)")):
        axis.scatter(*points[:count].T, s=3, color="#9a9a9a", alpha=0.35, label="normal, same positions", rasterized=True)
        axis.scatter(*points[count:].T, s=3, color=VIOLET, alpha=0.35, label="inside abnormal regions", rasterized=True)
        axis.set_title(title, fontsize=9.5)
        axis.set_xticks([])
        axis.set_yticks([])
    low_q, high_q = np.percentile(projected, [1, 99], axis=0)
    pad = 0.08 * (high_q - low_q)
    axes[0].set_xlim(low_q[0] - pad[0], high_q[0] + pad[0])
    axes[0].set_ylim(low_q[1] - pad[1], high_q[1] + pad[1])
    outside = int((~((projected >= low_q - pad) & (projected <= high_q + pad)).all(1)).sum())
    axes[0].text(0.99, 0.01, f"zoomed to the 1st-99th percentile; {outside} points outside", transform=axes[0].transAxes,
                 ha="right", va="bottom", fontsize=7, color=INK_2)
    axes[0].legend(loc="upper left", fontsize=7.5, markerscale=4)
    axis = axes[2]
    bins = np.logspace(np.log10(max(1e-7, min(gap_normal.min(), gap_abnormal.min()))),
                       np.log10(max(gap_normal.max(), gap_abnormal.max())), 40)
    axis.hist(gap_normal, bins=bins, color="#9a9a9a", alpha=0.6, label="normal, same positions")
    axis.hist(gap_abnormal, bins=bins, color=VIOLET, alpha=0.6, label="inside abnormal regions")
    axis.set_xscale("log")
    axis.set_xlabel("1 - cosine to the nearest item (log)")
    axis.set_ylabel("Queries")
    axis.set_title(f"Memory distance AUC {memory_auc:.2f}; linear probe on queries {probe_auc:.2f}", fontsize=9.5)
    axis.legend(fontsize=7.5)
    fig.tight_layout(w_pad=2)
    save(fig, "memory_query_space")
    print(json.dumps({k: v for k, v in stats.items() if k != "usage"}, indent=2))


def ablations(device: torch.device) -> None:
    table = frame_table()
    sample = evenly([(v, f) for v, f, y in table if y == 0], 80) + evenly([(v, f) for v, f, y in table if y == 1], 80)
    rows = []
    for label, run in ABLATION_MODELS.items():
        checkpoint = Path("checkpoints") / run / "last.pt"
        if not checkpoint.is_file():
            print(f"  skipped {run}: no checkpoint")
            continue
        probe = Probe(checkpoint, device)
        items = probe.model.memory.items
        m = items.shape[0]
        counts = np.zeros(m)
        for video, frame in sample:
            counts += np.bincount(probe(video, frame)["similarity"].argmax(1), minlength=m)
        share = counts / counts.sum()
        nonzero = share[share > 0]
        similarity = (items @ items.t()).cpu().numpy()
        off = similarity[~np.eye(m, dtype=bool)]
        metrics = json.loads((Path("results") / run / "metrics.json").read_text(encoding="utf-8"))
        rows.append({"setting": label, "run_name": run, "items": m, "items_used_over_1pct": int((share > 0.01).sum()),
                     "usage_entropy_bits": float(-(nonzero * np.log2(nonzero)).sum()),
                     "max_item_share": float(share.max()), "mean_offdiag_cosine": float(off.mean()),
                     "max_offdiag_cosine": float(off.max()), "auc": metrics["auc"],
                     "auc_dist_only": metrics["auc_dist_only"]})
        del probe
        torch.cuda.empty_cache()
    with (OUT / "memory_ablation_usage.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    usage_figure(rows)
    for r in rows:
        print(r)


def usage_figure(rows: list[dict] | None = None) -> None:
    """Items used and busiest-item share for every retrained memory model (brief 7.1 collapse check)."""
    if rows is None:
        with (OUT / "memory_ablation_usage.csv").open(encoding="utf-8", newline="") as handle:
            rows = [{k: (float(v) if k not in ("setting", "run_name") else v) for k, v in r.items()}
                    for r in csv.DictReader(handle)]
    apply_style()
    groups = [("A2", "Memory size M"), ("A3", "Memory loss weights"), ("A6", "Read temperature")]
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 5.6), sharey="row",
                             )
    for column, (prefix, title) in enumerate(groups):
        sub = [r for r in rows if r["setting"].startswith(prefix)]
        labels = [r["setting"].split(" ", 1)[1].replace("lambda", "\u03bb").replace("tau", "\u03c4") for r in sub]
        x = np.arange(len(sub))
        top, bottom = axes[0, column], axes[1, column]
        used = [100 * r["items_used_over_1pct"] / r["items"] for r in sub]
        top.bar(x, used, width=0.6, color=MEMORY)
        for xi, r, u in zip(x, sub, used):
            top.annotate(f"{int(r['items_used_over_1pct'])} of {int(r['items'])}", (xi, u), xytext=(0, 3),
                         textcoords="offset points", ha="center", fontsize=8, color=INK)
        top.set_ylim(0, 115)
        top.set_title(f"{prefix}  {title}", loc="left")
        share = [100 * r["max_item_share"] for r in sub]
        colours = ["#d1495b" if v >= 90 else "#9a9a9a" for v in share]
        bottom.bar(x, share, width=0.6, color=colours)
        for xi, v in zip(x, share):
            bottom.annotate(f"{v:.0f}", (xi, v), xytext=(0, 3), textcoords="offset points", ha="center",
                            fontsize=8, color=INK)
        bottom.axhline(90, color="#d1495b", linewidth=1.1, linestyle=(0, (4, 3)))
        bottom.set_ylim(0, 110)
        for axis in (top, bottom):
            axis.set_xticks(x, labels, fontsize=8)
            axis.grid(axis="x", visible=False)
    axes[0, 0].set_ylabel("Items used (% of M)")
    axes[1, 0].set_ylabel("Busiest item (% of queries)")
    axes[1, 2].annotate("collapse warning (90 %)", (1.0, 90), xycoords=("axes fraction", "data"), xytext=(0, 4),
                        textcoords="offset points", ha="right", fontsize=7.5, color="#d1495b")
    fig.tight_layout(h_pad=2.0)
    save(fig, "memory_ablation_usage")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("part", choices=("core", "ablations", "usage-figure"))
    args = parser.parse_args()
    apply_style()
    if args.part == "usage-figure":     # redraw from memory_ablation_usage.csv, no GPU needed
        usage_figure()
        return
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    {"core": core, "ablations": ablations}[args.part](device)


if __name__ == "__main__":
    main()
