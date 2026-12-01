"""Run deterministic exploratory analysis and save tables/figures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.analysis.eda import run_eda


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("ped2", "avenue", "all"), default="all")
    parser.add_argument("--dataset-root", type=Path, default=Path("dataset"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--labels", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=Path("reports/generated/eda"))
    parser.add_argument("--max-frames-per-video", type=int, default=120)
    parser.add_argument("--seed", type=int, default=2020)
    args = parser.parse_args()
    names = ("ped2", "avenue") if args.dataset == "all" else (args.dataset,)
    summaries = {}
    for name in names:
        labels_path = args.labels or args.data_dir / f"frame_labels_{name}.npy"
        summary = run_eda(
            args.dataset_root,
            name,
            labels_path if labels_path.is_file() else None,
            args.output_root,
            args.max_frames_per_video,
            args.seed,
        )
        summaries[name] = summary
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
