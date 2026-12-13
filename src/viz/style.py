"""One visual system for every figure in the report, README and demo.

Design rules (applied here once so individual plots cannot drift):

* Colour carries identity, and each identity keeps its colour in every figure:
  memory = blue, no memory = orange. Paper numbers are never a series colour;
  they are a grey dashed reference or a hollow grey marker labelled "paper".
* AUC differences in this project are a few points, so comparisons use dot and
  dumbbell plots on a truncated axis. Bars always start at zero and are used
  only for quantities that do (speed, counts).
* Hairline solid grids, no top/right spines, 2 px lines, >= 8 px markers.
* Text uses ink colours only, never a series colour.

The categorical slots below were checked with the data-viz palette validator
(all-pairs CVD and normal-vision separation pass on a white surface). Orange
and aqua sit below 3:1 contrast, so charts that use them carry direct labels.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

MEMORY = "#257de0"
NO_MEMORY = "#f47230"
AQUA = "#00b894"
VIOLET = "#6a4ce2"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
PAPER = "#8a8a8a"
WASH = "#efefef"
SEQUENTIAL = "Blues"

FIGURE_DIR = Path("report/figures")


def _font_family() -> list[str]:
    available = {font.name for font in font_manager.fontManager.ttflist}
    preferred = [name for name in ("Segoe UI", "Helvetica Neue", "Arial") if name in available]
    return preferred + ["DejaVu Sans"]


def apply_style() -> None:
    """Install the project's matplotlib defaults."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": _font_family(),
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "semibold",
            "axes.titlelocation": "left",
            "axes.titlepad": 10,
            "axes.labelsize": 9.5,
            "axes.labelcolor": INK_2,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "grid.linestyle": "-",
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "xtick.major.pad": 5,
            "ytick.major.pad": 5,
            "lines.linewidth": 2.0,
            "lines.solid_capstyle": "round",
            "lines.solid_joinstyle": "round",
            "lines.markersize": 7,
            "legend.frameon": False,
            "legend.fontsize": 8.5,
            "legend.handlelength": 1.6,
            "text.color": INK,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "figure.dpi": 110,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def reference_line(axis, value: float, label: str, orientation: str = "h", **kwargs) -> None:
    """Draw a named dashed reference (paper number, threshold, default)."""
    style = {"color": PAPER, "linestyle": (0, (6, 4)), "linewidth": 1.4, "zorder": 1}
    style.update(kwargs)
    if orientation == "h":
        axis.axhline(value, **style)
        axis.annotate(
            label,
            xy=(1.0, value),
            xycoords=("axes fraction", "data"),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            ha="left",
            fontsize=8,
            color=INK_2,
            annotation_clip=False,
        )
    else:
        axis.axvline(value, **style)
        axis.annotate(
            label,
            xy=(value, 1.0),
            xycoords=("data", "axes fraction"),
            xytext=(0, 4),
            textcoords="offset points",
            va="bottom",
            ha="center",
            fontsize=8,
            color=INK_2,
            annotation_clip=False,
        )


def caption_note(figure, text: str) -> None:
    """Small provenance line at the bottom-left of a figure."""
    figure.text(0.01, 0.005, text, fontsize=7, color=INK_2, ha="left", va="bottom")


def save(figure, name: str, directory: Path = FIGURE_DIR) -> Path:
    """Save a figure as vector PDF (LaTeX) and 200-dpi PNG (README, demo)."""
    directory.mkdir(parents=True, exist_ok=True)
    pdf_path = directory / f"{name}.pdf"
    figure.savefig(pdf_path, bbox_inches="tight", pad_inches=0.05)
    figure.savefig(directory / f"{name}.png", dpi=200, bbox_inches="tight", pad_inches=0.05)
    plt.close(figure)
    return pdf_path
