"""A5: test-time memory update policy and update gate gamma (brief Section 9, SHOULD).

Re-evaluates one saved checkpoint under each policy; no training. Settings:

* gated update with the paper's gamma = 0.01, carried across videos (the logged run);
* gamma in {0.005, 0.02} and "no threshold" (update after every frame);
* no test-time update;
* gated update (gamma = 0.01), memory reset at the start of every video.

An evaluation whose ``metrics.json`` already exists is reused, so re-running the
script only fills in what is missing. Writes ``results/ablations/A5.csv`` in the
ablation schema of brief Section 9.1.

Usage::

    python -m scripts.run_a5_sweep --checkpoint checkpoints/ped2_pred_mem_e20_s2020/epoch_20.pt
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from src.evaluate import evaluate_checkpoint

# (setting, gamma, update allowed, reset per video)
SETTINGS: tuple[tuple[str, float, bool, bool], ...] = (
    ("gated_update", 0.01, True, False),
    ("gamma_0.005", 0.005, True, False),
    ("gamma_0.02", 0.02, True, False),
    ("gamma_inf", float("inf"), True, False),
    ("no_update", 0.01, False, False),
    ("reset_per_video", 0.01, True, True),
)
FIELDS = ("setting", "gamma", "memory_update", "reset_per_video", "seed", "epochs", "auc",
          "auc_psnr_only", "auc_dist_only", "macro_auc", "scored_frames", "run_name")


def evaluate(setting: tuple[str, float, bool, bool], args: argparse.Namespace) -> dict[str, Any]:
    name, gamma, update, reset = setting
    logged = Path("results") / args.checkpoint.parent.name / "metrics.json"
    output = args.output / "A5_runs" / name
    if name == "gated_update" and logged.is_file():
        return json.loads(logged.read_text(encoding="utf-8"))
    if (output / "metrics.json").is_file():
        return json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    return evaluate_checkpoint(args.checkpoint, args.dataset_root, args.labels, output_dir=output,
                               allow_memory_update=update, reset_per_video=reset, gamma=gamma)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, default=Path("dataset"))
    parser.add_argument("--labels", type=Path, default=Path("data/frame_labels_ped2.npy"))
    parser.add_argument("--output", type=Path, default=Path("results/ablations"))
    args = parser.parse_args()
    rows = []
    for setting in SETTINGS:
        metrics = evaluate(setting, args)
        name, gamma, update, reset = setting
        rows.append({
            "setting": name,
            "gamma": "inf" if gamma == float("inf") else gamma,
            "memory_update": update,
            "reset_per_video": reset,
            "seed": metrics["seed"],
            "epochs": metrics.get("checkpoint_epoch"),
            "auc": metrics["auc"],
            "auc_psnr_only": metrics["auc_psnr_only"],
            "auc_dist_only": metrics["auc_dist_only"],
            "macro_auc": metrics["macro_auc"],
            "scored_frames": metrics["scored_frames"],
            "run_name": args.checkpoint.parent.name,
        })
        print(f"{name:16s} AUC {100 * metrics['auc']:.2f}")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "A5.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {args.output / 'A5.csv'}")


if __name__ == "__main__":
    main()
