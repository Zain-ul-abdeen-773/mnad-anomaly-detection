"""Build the public results web app in ``docs/`` (served by GitHub Pages).

The site is static: ``docs/index.html`` and ``docs/assets/`` are hand-written,
and this script writes everything that comes from the project's results:

* ``docs/data/site.json``: headline table, key numbers (parsed from the report's
  generated ``numbers.tex``, so the site and the PDFs cannot disagree), speed
  table, what was not run, figure captions, and the logged operating curve.
* ``docs/data/stream_<dataset>.json``: per-frame PSNR, memory distance, offline
  score and frame labels of every test video, plus the normal-only calibration.
  The browser replays the streaming pipeline (calibrate, fuse, EMA, persistence,
  alert metrics) on these, and checks itself against ``operating_curve.csv``.
* ``docs/figures/*.png`` (resized report figures) and ``docs/downloads/*.pdf``.

Nothing here runs a model; it needs only ``results/`` and ``report/``.

Usage::

    python -m scripts.build_site
"""

from __future__ import annotations

import json
import re
import shutil
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from demo import console_data as data
from scripts.run_offline_analyses import (
    EMA_ALPHA,
    ONLINE_RUNS,
    PERSISTENCE_SECONDS,
    PREDICTION_OFFSET,
    _per_video_labels,
    _videos,
)

DOCS = Path("docs")
RESULTS = Path("results")
NUMBERS = Path("report/latex/generated/numbers.tex")
DOWNLOADS = {
    "MNAD-SA_report.pdf": Path("report/MNAD-SA_report.pdf"),
    "viva_prep_guidebook.pdf": Path("report/viva_prep_guidebook.pdf"),
}
FIGURE_WIDTH = 1500  # px; the report figures are rendered larger than a page needs


def report_numbers(path: Path = NUMBERS) -> dict[str, str]:
    """Macro name -> plain-text value from the report's generated numbers file."""
    numbers = {}
    for name, value in re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}", path.read_text("utf-8")):
        if name.endswith("Txt"):
            continue
        value = re.sub(r"\\ensuremath\{(.*)\}", r"\1", value)
        value = value.replace("{,}", ",").replace("-", "\u2212")
        numbers[name] = value
    return numbers


def _sig(values: np.ndarray, digits: int = 7) -> list[float]:
    """Round to significant digits: keeps the 1e-6 memory distances exact enough."""
    return [float(f"{v:.{digits}g}") for v in np.asarray(values, dtype=np.float64)]


def stream_payload(dataset: str) -> dict[str, Any]:
    run, calibration_name, fps = ONLINE_RUNS[dataset]
    archive = np.load(RESULTS / run / "scores.npz")
    calibration = json.loads((RESULTS / calibration_name).read_text(encoding="utf-8"))
    labels = _per_video_labels(dataset, archive, PREDICTION_OFFSET)
    videos = {}
    for name in _videos(archive):
        videos[name] = {
            "psnr": _sig(archive[f"{name}__psnr"]),
            "dist": _sig(archive[f"{name}__dist"]),
            "offline": [round(float(v), 4) for v in archive[f"{name}__score"]],
            "labels": [int(v) for v in labels[name]],
        }
    return {
        "dataset": dataset,
        "label": data.DATASET_LABEL[dataset],
        "run": run,
        "fps": fps,
        "offset": PREDICTION_OFFSET,
        "ema_alpha": EMA_ALPHA,
        "persistence_seconds": list(PERSISTENCE_SECONDS),
        "calibration": {
            "file": calibration_name,
            "source_videos": calibration["source_videos"],
            "psnr_low": calibration["psnr_low"],
            "psnr_high": calibration["psnr_high"],
            "distance_low": calibration["distance_low"],
            "distance_high": calibration["distance_high"],
            "lambda": calibration["score_lambda"],
            "percentiles": calibration["score_percentiles"],
            "default_percentile": "99.5",
        },
        "videos": videos,
    }


def copy_figures() -> list[dict[str, str]]:
    out = DOCS / "figures"
    out.mkdir(parents=True, exist_ok=True)
    figures = []
    for group, items in (("evidence", data.EVIDENCE_FIGURES), ("memory", data.MEMORY_FIGURES)):
        for figure in items:
            source = data.FIGURES / f"{figure.name}.png"
            if not source.is_file():
                continue
            with Image.open(source) as image:
                if image.width > FIGURE_WIDTH:
                    height = round(image.height * FIGURE_WIDTH / image.width)
                    image = image.resize((FIGURE_WIDTH, height), Image.LANCZOS)
                image.save(out / source.name, optimize=True)
            figures.append({"file": f"figures/{source.name}", "title": figure.title,
                            "caption": figure.caption, "group": group})
    return figures


def copy_downloads() -> list[dict[str, Any]]:
    out = DOCS / "downloads"
    out.mkdir(parents=True, exist_ok=True)
    files = []
    for name, source in DOWNLOADS.items():
        if source.is_file():
            shutil.copy2(source, out / name)
            files.append({"file": f"downloads/{name}", "bytes": source.stat().st_size})
    return files


def site_payload(figures: list[dict[str, str]], downloads: list[dict[str, Any]]) -> dict[str, Any]:
    operating = [
        {key: row[key] for key in ("dataset", "threshold_percentile", "threshold", "persistence_seconds",
                                   "persistence_frames", "alerts", "false_alarms", "normal_hours",
                                   "events", "events_detected")}
        for row in data.operating_rows()
    ]
    return {
        "generated": date.today().isoformat(),
        "numbers": report_numbers(),
        "headline": {"headers": data.HEADLINE_HEADERS, "rows": data.headline_rows()},
        "speed": {"headers": data.SPEED_HEADERS, "rows": data.speed_rows()},
        "not_run": [list(item) for item in data.NOT_RUN],
        "figures": figures,
        "downloads": downloads,
        "operating_logged": operating,
    }


def main() -> None:
    (DOCS / "data").mkdir(parents=True, exist_ok=True)
    (DOCS / ".nojekyll").write_text("", encoding="utf-8")
    for dataset in ONLINE_RUNS:
        payload = stream_payload(dataset)
        (DOCS / "data" / f"stream_{dataset}.json").write_text(
            json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    payload = site_payload(copy_figures(), copy_downloads())
    (DOCS / "data" / "site.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"site data written to {DOCS}/ ({len(payload['figures'])} figures, "
          f"{len(payload['downloads'])} downloads, {len(payload['operating_logged'])} logged operating points)")


if __name__ == "__main__":
    main()
