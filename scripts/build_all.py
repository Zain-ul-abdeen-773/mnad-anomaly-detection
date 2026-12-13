"""Rebuild every analysis, figure, the report and the site from trained runs.

This is the ``report`` stage of the DVC pipeline (``dvc repro report``), and can
also be run on its own:

    python -m scripts.build_all              # everything, in order
    python -m scripts.build_all --list       # show the steps
    python -m scripts.build_all --from figures
    python -m scripts.build_all --no-gpu     # skip steps that re-run a network

Steps that re-run a network on the GPU are skipped when their output already
exists (delete the output to redo one); the cheap steps always run. The order
matters: each step reads files the earlier ones wrote.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

E20 = "checkpoints/ped2_pred_mem_e20_s2020/epoch_20.pt"
PED2_LABELS = "data/frame_labels_ped2.npy"
LATEX = Path("report/latex")


@dataclass(frozen=True)
class Step:
    name: str
    command: list[str]
    gpu: bool = False
    skip_if: str | None = None        # an output whose presence means "already done"


def py(*args: str) -> list[str]:
    return [sys.executable, "-m", *args]


def a10(memory: str, epochs: int) -> Step:
    run = f"ped2_pred_{memory}_e{epochs}_s2020"
    output = f"results/ablations/A10/{run}/auc_vs_epoch.csv"
    return Step(f"A10 {run}", py("scripts.eval_checkpoints", "--checkpoint-dir", f"checkpoints/{run}",
                                 "--labels", PED2_LABELS, "--output", output), gpu=True, skip_if=output)


STEPS: tuple[Step, ...] = (
    Step("summary", py("scripts.make_tables")),
    Step("score ablations (A1 A4 A9 E2 E12)", py("scripts.analyze_scores")),
    Step("seeds (A8)", py("scripts.aggregate_seed_results")),
    Step("update policy (A5)", py("scripts.run_a5_sweep", "--checkpoint", E20), gpu=True,
         skip_if="results/ablations/A5.csv"),
    Step("local scoring (E1)", py("scripts.run_extended_eval", "--checkpoint", E20, "--labels", PED2_LABELS,
                                  "--output", "results/ablations"), gpu=True, skip_if="results/ablations/E1.csv"),
    Step("E1 sweep", py("scripts.run_offline_analyses", "--only", "e1"), gpu=True,
         skip_if="results/ablations/E1_sweep.csv"),
    Step("distance and fp16 (A7 E9)", py("scripts.run_offline_analyses", "--only", "a7"), gpu=True,
         skip_if="results/ablations/A7.csv"),
    Step("online price", py("scripts.run_offline_analyses", "--only", "online")),
    Step("min-max artefact", py("scripts.run_offline_analyses", "--only", "minmax")),
    Step("corruption grid (E4)", py("scripts.robustness_eval", "--checkpoints", E20,
                                     "checkpoints/ped2_pred_nomem_e20_s2020/epoch_20.pt",
                                     "checkpoints/ped2_pred_mem_e2_s2020/last.pt",
                                     "checkpoints/ped2_pred_nomem_e2_s2020/last.pt",
                                     "checkpoints/ped2_pred_mem_aug_s2020/last.pt"), gpu=True),
    Step("retraining ablations (A2 A3 A6 E13)", py("scripts.collect_retraining_ablations")),
    a10("mem", 20), a10("nomem", 20), a10("mem", 60), a10("nomem", 60),
    Step("alerts per video", py("scripts.eval_alerts", "--checkpoint", E20, "--calibration",
                                "results/calibration_ped2_e20.json", "--output",
                                "results/alert_metrics_ped2_e20.json"), gpu=True,
         skip_if="results/alert_metrics_ped2_e20.json"),
    Step("localisation Ped2", py("scripts.localisation_eval", "--dataset", "ped2"), gpu=True,
         skip_if="results/analysis/localisation_ped2.csv"),
    Step("localisation Avenue", py("scripts.localisation_eval", "--dataset", "avenue"), gpu=True,
         skip_if="results/analysis/localisation_avenue.csv"),
    Step("qualitative figures (E3)", py("scripts.qualitative_figures"), gpu=True,
         skip_if="results/analysis/memory_stats.json"),
    Step("memory interpretability", py("scripts.memory_interpretability", "core"), gpu=True,
         skip_if="results/analysis/memory_query_space.json"),
    Step("memory of retrained models", py("scripts.memory_interpretability", "ablations"), gpu=True,
         skip_if="results/analysis/memory_ablation_usage.csv"),
    Step("speed table (E9)", py("scripts.speed_table"), gpu=True, skip_if="results/analysis/speed_table.csv"),
    Step("deep analysis", py("scripts.deep_analysis")),
    Step("figures", py("scripts.make_figures")),
    Step("report numbers", py("scripts.make_report_assets")),
    Step("report PDFs", [sys.executable, "-m", "scripts.build_all", "--latex-only"]),
    Step("verify report", py("scripts.verify_report")),
    Step("site data", py("scripts.build_site")),
)


def pdflatex(source: str, jobname: str | None = None, public: bool = False) -> None:
    command = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error"]
    if jobname:
        command.append(f"-jobname={jobname}")
    command.append(r"\def\publicbuild{1}\input{main.tex}" if public else source)
    for _ in range(3):                    # cross-references settle on the third pass
        result = subprocess.run(command, cwd=LATEX, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"pdflatex failed on {jobname or source}; see {LATEX}/{jobname or source}.log")


def build_latex() -> None:
    """Same three documents as report/latex/build.ps1, on any platform."""
    pdflatex("main.tex")                                         # submission copy (local authors.tex)
    pdflatex("main.tex", jobname="MNAD-SA_report", public=True)  # public copy, no student identifiers
    shutil.move(LATEX / "MNAD-SA_report.pdf", Path("report/MNAD-SA_report.pdf"))
    for suffix in (".aux", ".log", ".out", ".toc"):
        (LATEX / f"MNAD-SA_report{suffix}").unlink(missing_ok=True)
    pdflatex("viva_guidebook.tex")
    shutil.copy(LATEX / "viva_guidebook.pdf", Path("report/viva_prep_guidebook.pdf"))
    print("built report/MNAD-SA_report.pdf and report/viva_prep_guidebook.pdf")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--from", dest="start", default=None, help="start at the first step whose name contains this")
    parser.add_argument("--no-gpu", action="store_true")
    parser.add_argument("--latex-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.latex_only:
        build_latex()
        return
    steps = list(STEPS)
    if args.start:
        index = next((i for i, s in enumerate(steps) if args.start.lower() in s.name.lower()), None)
        if index is None:
            raise SystemExit(f"no step matches {args.start!r}")
        steps = steps[index:]
    for number, step in enumerate(steps, 1):
        tag = f"[{number:2d}/{len(steps)}] {step.name}"
        if args.list:
            print(f"{tag}{'  (GPU)' if step.gpu else ''}")
            continue
        if step.skip_if and Path(step.skip_if).exists():
            print(f"{tag}: done ({step.skip_if} exists)")
            continue
        if step.gpu and args.no_gpu:
            print(f"{tag}: skipped (--no-gpu)")
            continue
        start = time.monotonic()
        print(f"{tag} ...", flush=True)
        result = subprocess.run(step.command)
        if result.returncode != 0:
            raise SystemExit(f"{tag} failed (exit {result.returncode})")
        print(f"{tag}: ok in {time.monotonic() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
