"""Generate every number and table in the LaTeX report from ``results/``.

Nothing in ``report/latex/main.tex`` is typed by hand except the published
paper numbers (``src/eval/paper.py``), which are always labelled "paper".
This script writes:

* ``report/latex/generated/numbers.tex``: one ``\\newcommand`` per number;
* ``report/latex/generated/tab_*.tex``: booktabs tables, one per experiment.

Missing inputs are reported and the matching table is replaced by a visible
"not available" line, so the report can never silently show stale numbers.

Usage::

    python -m scripts.make_report_assets
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Callable, Iterable

import numpy as np

from src.eval.paper import PAPER_AUC

RESULTS = Path("results")
ABL = RESULTS / "ablations"
ANALYSIS = RESULTS / "analysis"
OUT = Path("report/latex/generated")
DATASET = {"ped2": "Ped2", "avenue": "Avenue"}
VARIANT = {"pred": "Prediction", "recon": "Reconstruction"}

_macros: dict[str, str] = {}
_missing: list[str] = []


# ------------------------------------------------------------------ helpers
def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def pct(value: float | str, digits: int = 2) -> str:
    return f"{100 * float(value):.{digits}f}"


def macro(name: str, value: Any) -> None:
    """Register ``\\name`` -> value. Names must be letters only (TeX rule)."""
    if not re.fullmatch(r"[A-Za-z]+", name):
        raise ValueError(f"Invalid macro name {name!r}")
    if name in _macros:
        raise ValueError(f"Duplicate macro {name!r}")
    text = str(value)
    # Signed numbers get a true minus sign in text and in math mode alike, plus a
    # ``<name>Txt`` variant in the surrounding text font for display use (the cover).
    if re.fullmatch(r"[+-]\d+(\.\d+)?", text):
        _macros[name] = rf"\ensuremath{{{text}}}"
        _macros[name + "Txt"] = text.replace("-", r"\textminus{}", 1)
    else:
        _macros[name] = text


def tex_escape(text: str) -> str:
    return (text.replace("\\", r"\textbackslash{}").replace("&", r"\&").replace("%", r"\%")
            .replace("_", r"\_").replace("#", r"\#"))


def table(name: str, columns: str, header: Iterable[str], rows: Iterable[Iterable[Any]],
          midrules: Iterable[int] = ()) -> None:
    """Write a booktabs tabular; ``midrules`` are row indices preceded by a rule."""
    rules = set(midrules)
    lines = [rf"\begin{{tabular}}{{{columns}}}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    for index, row in enumerate(rows):
        if index in rules:
            lines.append(r"\midrule")
        lines.append(" & ".join(_signed(str(cell)) for cell in row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / f"tab_{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _signed(cell: str) -> str:
    """Typeset a bare signed number with a true minus sign."""
    return f"${cell}$" if re.fullmatch(r"[+-]\d+(\.\d+)?", cell) else cell


def guarded(*paths: Path) -> Callable:
    """Run a section only if its inputs exist; otherwise record what is missing."""
    def wrap(function: Callable[[], None]) -> Callable[[], None]:
        def run() -> None:
            absent = [p for p in paths if not p.exists()]
            if absent:
                _missing.extend(p.as_posix() for p in absent)
                stub = rf"\textit{{Not available: {tex_escape(absent[0].as_posix())} is missing.}}"
                (OUT / f"tab_{function.__name__}.tex").write_text(stub + "\n", encoding="utf-8")
                return
            function()
        return run
    return wrap


_RUN_WORDS = {"ped2": "Ped", "avenue": "Avenue", "pred": "Pred", "recon": "Recon", "mem": "Mem",
              "nomem": "Nomem", "e1": "One", "e2": "Two", "e20": "Twenty", "s2020": "", "s2021": "SeedB",
              "s2022": "SeedC", "pilot": "Pilot", "e60": "Sixty",
              # retraining ablations (A2, A3, A6, E13, recon learning rate)
              "m5": "MFive", "m20": "MTwenty", "m50": "MFifty", "lam0": "LamZero", "lam001": "LamHundredth",
              "lam1": "LamOne", "tau05": "TauHalf", "tau01": "TauTenth", "aug": "Aug", "lr2e4": "LrFast"}


def run_macro(run: str) -> str:
    """``ped2_pred_mem_e20_s2020`` -> ``PedPredMemTwenty``; seeds 2021/2022 -> ``SeedB``/``SeedC``."""
    return "".join(_RUN_WORDS[part] for part in run.split("_"))


def best(values: list[float]) -> float:
    return max(values)


def bold_if(value: str, condition: bool) -> str:
    return rf"\textbf{{{value}}}" if condition else value


# ------------------------------------------------------------------ sections
@guarded(RESULTS / "summary.csv")
def headline() -> None:
    rows = {r["run_name"]: r for r in read_csv(RESULTS / "summary.csv")}
    order = [
        ("ped2", "pred", 2), ("ped2", "pred", 20), ("ped2", "recon", 2),
        ("avenue", "pred", 2), ("avenue", "recon", 2),
    ]
    body, rules = [], []
    for dataset, variant, epochs in order:
        if body and dataset == "avenue" and not rules:
            rules.append(len(body))
        cells = [DATASET[dataset], VARIANT[variant], str(epochs)]
        suffix = f"_e{epochs}_s2020"
        ours = {}
        for memory in (False, True):
            run = f"{dataset}_{variant}_{'mem' if memory else 'nomem'}{suffix}"
            ours[memory] = 100 * float(rows[run]["auc"])
        for memory in (False, True):
            cells.append(bold_if(f"{ours[memory]:.2f}", ours[memory] >= ours[not memory]))
        cells.append(f"{ours[True] - ours[False]:+.2f}")
        cells += [f"{PAPER_AUC[(dataset, variant, False)]:.1f}", f"{PAPER_AUC[(dataset, variant, True)]:.1f}"]
        body.append(cells)
    gaps, gains = [], []
    for dataset, variant, epochs in order:
        if epochs != 2:
            continue
        ours = {m: 100 * float(rows[f"{dataset}_{variant}_{'mem' if m else 'nomem'}_e2_s2020"]["auc"])
                for m in (False, True)}
        gaps += [PAPER_AUC[(dataset, variant, m)] - ours[m] for m in (False, True)]
        gains.append(ours[True] - ours[False])
    macro("paperGapMin", f"{min(gaps):.1f}")
    macro("paperGapMax", f"{max(gaps):.1f}")
    macro("memGainMin", f"{min(gains):+.2f}")
    macro("memGainMax", f"{max(gains):+.2f}")
    table("headline", "lllrrrrr",
          ["Dataset", "Variant", "Epochs", "No mem.", "Memory", r"$\Delta$", "No mem. (paper)", "Memory (paper)"],
          body, rules)
    for run, row in rows.items():
        name = run_macro(run)
        macro(f"auc{name}", pct(row["auc"]))
        if row.get("auc_dist_only"):
            macro(f"distauc{name}", pct(row["auc_dist_only"]))
        if row.get("auc_psnr_only"):
            macro(f"psnrauc{name}", pct(row["auc_psnr_only"]))
    for (dataset, variant, memory), value in PAPER_AUC.items():
        macro(f"paper{_RUN_WORDS[dataset]}{_RUN_WORDS[variant]}{'Mem' if memory else 'Nomem'}", f"{value:.1f}")


@guarded(ABL / "A1.csv")
def a1_memory() -> None:
    rows = read_csv(ABL / "A1.csv")
    grouped: dict[tuple[str, str], dict[str, float]] = {}
    for row in rows:
        grouped.setdefault((row["dataset"], row["variant"]), {})[row["setting"]] = float(row["auc"])
    body = []
    for (dataset, variant), values in grouped.items():
        gain = 100 * (values["memory_on"] - values["memory_off"])
        paper_gain = PAPER_AUC[(dataset, variant, True)] - PAPER_AUC[(dataset, variant, False)]
        body.append([DATASET[dataset], VARIANT[variant], pct(values["memory_off"]), pct(values["memory_on"]),
                     f"{gain:+.2f}", f"{paper_gain:+.1f}"])
    table("a1_memory", "llrrrr",
          ["Dataset", "Variant", "No memory", "Memory", r"Gain (ours)", "Gain (paper)"], body)


@guarded(ABL / "A8.csv")
def a8_seeds() -> None:
    rows = [r for r in read_csv(ABL / "A8.csv") if r["seed"].isdigit()]
    seeds = sorted({r["seed"] for r in rows})
    values = {(r["memory"] == "True", r["seed"]): float(r["frame_auc"]) for r in rows}
    body = []
    for seed in seeds:
        mem, nomem = values[(True, seed)], values[(False, seed)]
        body.append([seed, pct(nomem), pct(mem), f"{100 * (mem - nomem):+.2f}"])
    mem_all = [100 * values[(True, s)] for s in seeds]
    nomem_all = [100 * values[(False, s)] for s in seeds]
    body.append([r"mean $\pm$ s.d.", rf"{mean(nomem_all):.2f} $\pm$ {stdev(nomem_all):.2f}",
                 rf"{mean(mem_all):.2f} $\pm$ {stdev(mem_all):.2f}", f"{mean(mem_all) - mean(nomem_all):+.2f}"])
    table("a8_seeds", "lrrr", ["Seed", "No memory", "Memory", r"$\Delta$"], body, [len(seeds)])
    macro("seedMemMean", f"{mean(mem_all):.2f}")
    macro("seedMemSd", f"{stdev(mem_all):.2f}")
    macro("seedNomemMean", f"{mean(nomem_all):.2f}")
    macro("seedNomemSd", f"{stdev(nomem_all):.2f}")
    macro("seedGainMean", f"{mean(mem_all) - mean(nomem_all):+.2f}")
    gains = [m - n for m, n in zip(mem_all, nomem_all)]
    macro("seedGainMin", f"{min(gains):+.2f}")
    macro("seedGainMax", f"{max(gains):+.2f}")
    macro("seedCount", len(seeds))


@guarded(ABL / "A4.csv")
def a4_lambda() -> None:
    rows = read_csv(ABL / "A4.csv")
    aucs = [float(r["auc"]) for r in rows]
    body = [[f"{float(r['lambda']):.1f}", bold_if(pct(r["auc"]), float(r["auc"]) == best(aucs)),
             pct(r["macro_auc"])] for r in rows]
    table("a4_lambda", "lrr", [r"$\lambda$", "Frame AUC", "Macro AUC"], body)
    by_lambda = {float(r["lambda"]): float(r["auc"]) for r in rows}
    macro("lambdaZeroAuc", pct(by_lambda[0.0]))
    macro("lambdaDefaultAuc", pct(by_lambda[0.6]))
    macro("lambdaOneAuc", pct(by_lambda[1.0]))
    macro("lambdaPsnrGain", f"{100 * (by_lambda[1.0] - by_lambda[0.6]):.2f}")


@guarded(ABL / "A9.csv")
def a9_decomposition() -> None:
    rows = [r for r in read_csv(ABL / "A9.csv") if r["use_memory"] == "True"]
    body = [[DATASET[r["dataset"]], VARIANT[r["variant"]], pct(r["auc_psnr_only"]), pct(r["auc_dist_only"]),
             pct(r["auc_fused"]), f"{100 * (float(r['auc_fused']) - float(r['auc_psnr_only'])):+.2f}"]
            for r in sorted(rows, key=lambda r: (r["dataset"] != "ped2", r["variant"] != "pred"))]
    table("a9_decomposition", "llrrrr",
          ["Dataset", "Variant", "PSNR only", "Distance only", "Fused", "Fused $-$ PSNR"], body)


@guarded(ABL / "A5.csv")
def a5_policy() -> None:
    rows = read_csv(ABL / "A5.csv")
    label = {"gated_update": "Gated update, $\\gamma=0.01$, carried across videos (paper)",
             "gamma_0.005": "Gated update, $\\gamma=0.005$",
             "gamma_0.02": "Gated update, $\\gamma=0.02$",
             "gamma_inf": "Update after every frame (no threshold)",
             "no_update": "No test-time update",
             "reset_per_video": "Gated update, $\\gamma=0.01$, reset per video"}
    body = [[label[r["setting"]], pct(r["auc"]), pct(r["macro_auc"])] for r in rows]
    table("a5_policy", "lrr", ["Test-time memory policy", "Frame AUC", "Macro AUC"], body)
    values = {r["setting"]: float(r["auc"]) for r in rows}
    macro("policyGatedAuc", pct(values["gated_update"]))
    macro("policyNoUpdateAuc", pct(values["no_update"]))
    macro("policyResetAuc", pct(values["reset_per_video"]))
    macro("policyNoUpdateCost", f"{100 * (values['gated_update'] - values['no_update']):.2f}")
    macro("policyResetCost", f"{100 * (values['gated_update'] - values['reset_per_video']):.2f}")
    if {"gamma_0.005", "gamma_0.02", "gamma_inf"} <= values.keys():
        macro("policyGammaLowAuc", pct(values["gamma_0.005"]))
        macro("policyGammaHighAuc", pct(values["gamma_0.02"]))
        macro("policyUngatedAuc", pct(values["gamma_inf"]))
        macro("policyUngatedCost", f"{100 * (values['gated_update'] - values['gamma_inf']):.2f}")
        spread = [values[k] for k in ("gated_update", "gamma_0.005", "gamma_0.02", "gamma_inf")]
        macro("policyGammaSpread", f"{100 * (max(spread) - min(spread)):.2f}")


@guarded(ABL / "A7.csv")
def a7_distance() -> None:
    rows = read_csv(ABL / "A7.csv")
    body = [[r["epochs"], tex_escape(r["distance"]), pct(r["auc"]), pct(r["auc_dist_only"]), pct(r["macro_auc"])]
            for r in sorted(rows, key=lambda r: (int(r["epochs"]), r["distance"]))]
    table("a7_distance", "llrrr", ["Epochs", "Distance $D_t$", "Fused AUC", "Distance-only AUC", "Macro AUC"],
          body, [2])
    for r in rows:
        key = ("Mse" if r["distance"].startswith("mse") else "Ltwo") + ("Two" if r["epochs"] == "2" else "Twenty")
        macro(f"distFused{key}", pct(r["auc"]))
        macro(f"distOnly{key}", pct(r["auc_dist_only"]))
    by = {(r["distance"][:3], r["epochs"]): float(r["auc_dist_only"]) for r in rows}
    gains = [100 * (by[("l2 ", e)] - by[("mse", e)]) for e in ("2", "20")]
    macro("distOnlyGainMin", f"{min(gains):.1f}")
    macro("distOnlyGainMax", f"{max(gains):.1f}")


@guarded(ABL / "A10")
def a10_epochs() -> None:
    curves = {}
    for memory in ("mem", "nomem"):
        path = ABL / "A10" / f"ped2_pred_{memory}_e20_s2020" / "auc_vs_epoch.csv"
        curves[memory] = {int(r["epoch"]): float(r["auc"]) for r in read_csv(path)}
    epochs = sorted(curves["mem"])
    body = [[e, pct(curves["nomem"][e]), pct(curves["mem"][e]),
             f"{100 * (curves['mem'][e] - curves['nomem'][e]):+.2f}"] for e in epochs]
    table("a10_epochs", "rrrr", ["Epoch", "No memory", "Memory", r"$\Delta$"], body)
    macro("epochTwoOfTwentyMem", pct(curves["mem"][2]))
    macro("epochOneMem", pct(curves["mem"][1]))
    macro("epochFiveMem", pct(curves["mem"][5]))
    macro("epochTenMem", pct(curves["mem"][10]))


@guarded(ABL / "A10" / "ped2_pred_mem_e60_s2020" / "auc_vs_epoch.csv",
         ABL / "A10" / "ped2_pred_nomem_e60_s2020" / "auc_vs_epoch.csv")
def a10_long() -> None:
    """A10, second part: the 60-epoch schedule the paper uses (T_max = 60)."""
    curves = {}
    for memory in ("mem", "nomem"):
        path = ABL / "A10" / f"ped2_pred_{memory}_e60_s2020" / "auc_vs_epoch.csv"
        curves[memory] = {int(r["epoch"]): float(r["auc"]) for r in read_csv(path)}
    epochs = sorted(set(curves["mem"]) & set(curves["nomem"]))
    gains = {e: 100 * (curves["mem"][e] - curves["nomem"][e]) for e in epochs}
    body = [[e, pct(curves["nomem"][e]), pct(curves["mem"][e]), f"{gains[e]:+.2f}"] for e in epochs]
    table("a10_long", "rrrr", ["Epoch", "No memory", "Memory", r"$\Delta$"], body)
    last = epochs[-1]
    best_mem = max(epochs, key=lambda e: curves["mem"][e])
    best_nomem = max(epochs, key=lambda e: curves["nomem"][e])
    macro("sixtyLastEpoch", str(last))
    macro("sixtyMemEnd", pct(curves["mem"][last]))
    macro("sixtyNomemEnd", pct(curves["nomem"][last]))
    macro("sixtyGainEnd", f"{gains[last]:+.2f}")
    macro("sixtyMemBest", pct(curves["mem"][best_mem]))
    macro("sixtyMemBestEpoch", str(best_mem))
    macro("sixtyNomemBest", pct(curves["nomem"][best_nomem]))
    macro("sixtyNomemBestEpoch", str(best_nomem))
    macro("sixtyMemTwenty", pct(curves["mem"][20]))
    macro("sixtyNomemTwenty", pct(curves["nomem"][20]))
    macro("sixtyMemWins", str(sum(g > 0 for g in gains.values())))
    macro("sixtyCheckpoints", str(len(epochs)))
    macro("sixtyGapToPaperMem", f"{PAPER_AUC[('ped2', 'pred', True)] - 100 * curves['mem'][last]:.1f}")
    macro("sixtyGapToPaperNomem", f"{PAPER_AUC[('ped2', 'pred', False)] - 100 * curves['nomem'][last]:.1f}")


@guarded(ABL / "E1.csv", ABL / "E1_sweep.csv", ABL / "E1_self_test.csv")
def e1_local() -> None:
    rows = read_csv(ABL / "E1.csv")
    names = {"global": "Global (paper score)", "local": "Local: worst patch + top-$k$",
             "mixed": "Mixed: mean of global and local"}
    body = [[names[r["score_mode"]], pct(r["auc"]), pct(r["macro_auc"])] for r in rows]
    table("e1_local", "lrr", ["Score (Ped2 pred, 20 epochs)", "Frame AUC", "Macro AUC"], body)
    values = {r["score_mode"]: float(r["auc"]) for r in rows}
    macro("eOneGlobal", pct(values["global"]))
    macro("eOneLocal", pct(values["local"]))
    macro("eOneMixed", pct(values["mixed"]))
    sweep = read_csv(ABL / "E1_sweep.csv")
    runs = sorted({r["run_name"] for r in sweep}, key=lambda n: "e20" not in n)
    patches = sorted({int(r["patch"]) for r in sweep})
    fractions = sorted({float(r["topk_fraction"]) for r in sweep})
    body, rules = [], []
    for run in runs:
        if body:
            rules.append(len(body))
        for patch in patches:
            cells = ["20" if "e20" in run else "2", str(patch) + (" (frame)" if patch == 256 else "")]
            vals = {float(r["topk_fraction"]): float(r["auc"]) for r in sweep
                    if r["run_name"] == run and int(r["patch"]) == patch}
            cells += [pct(vals[f]) for f in fractions]
            body.append(cells)
    table("e1_sweep", "ll" + "r" * len(fractions),
          ["Epochs", "Patch"] + [f"$k={f:g}$" for f in fractions], body, rules)
    short = [r for r in sweep if "e2_" in r["run_name"] and int(r["patch"]) < 256]
    top = max(short, key=lambda r: float(r["auc"]))
    prereg = next(r for r in short if int(r["patch"]) == 32 and float(r["topk_fraction"]) == 0.1)
    macro("eOneShortBest", pct(top["auc"]))
    macro("eOneShortBestPatch", top["patch"])
    macro("eOneShortBestK", f"{float(top['topk_fraction']):g}")
    macro("eOneShortPrereg", pct(prereg["auc"]))
    test = read_csv(ABL / "E1_self_test.csv")
    worst_db = max(float(r["max_abs_psnr_difference_db"]) for r in test)
    worst_auc = max(float(r["abs_auc_difference"]) for r in test)
    macro("eOneSelfTestDb", f"{worst_db:.1e}")
    macro("eOneSelfTestAuc", f"{worst_auc:.1e}")
    macro("eOneSelfTestPassed", "passed" if all(r["passed"] == "True" for r in test) else "FAILED")


@guarded(ABL / "E2.csv")
def e2_smoothing() -> None:
    rows = read_csv(ABL / "E2.csv")
    body = []
    for r in rows:
        method = "Gaussian (offline)" if r["method"] == "gaussian" else "EMA (causal)"
        symbol = r"$\sigma$" if r["parameter"] == "sigma" else r"$\alpha$"
        body.append([method, f"{symbol} = {float(r['value']):g}", pct(r["auc"]), pct(r["macro_auc"])])
    first_ema = next(i for i, r in enumerate(rows) if r["method"] == "ema")
    table("e2_smoothing", "llrr", ["Smoother", "Setting", "Frame AUC", "Macro AUC"], body, [first_ema])
    gauss = [float(r["auc"]) for r in rows if r["method"] == "gaussian"]
    ema = {float(r["value"]): float(r["auc"]) for r in rows if r["method"] == "ema"}
    macro("smoothNone", pct(gauss[0]))
    macro("smoothGaussBest", pct(max(gauss)))
    macro("smoothEmaDefault", pct(ema[0.3]))


E4_MODELS = (("ped2_pred_nomem_e20_s2020", "No mem.\\ 20 ep"), ("ped2_pred_mem_e20_s2020", "Mem.\\ 20 ep"),
             ("ped2_pred_nomem_e2_s2020", "No mem.\\ 2 ep"), ("ped2_pred_mem_e2_s2020", "Mem.\\ 2 ep"),
             ("ped2_pred_mem_aug_s2020", "Mem.\\ 2 ep, E13"))
E4_LABELS = {"noise": r"Noise $\sigma$", "brightness": r"Brightness $\times$", "blur": "Blur kernel",
             "jpeg": "JPEG quality"}


@guarded(ABL / "E4.csv")
def e4_robustness() -> None:
    """Brief 10.6: the full corruption grid; every cell is the change from that model's own clean AUC."""
    rows = read_csv(ABL / "E4.csv")
    models = [(run, label) for run, label in E4_MODELS if any(r["run"] == run for r in rows)]
    clean = {r["run"]: float(r["auc"]) for r in rows if r["condition"] == "clean"}
    auc = {(r["condition"], r["level"], r["run"]): float(r["auc"]) for r in rows if r["condition"] != "clean"}
    body = [["Clean AUC", ""] + [pct(clean[run]) for run, _ in models]]
    drops: dict[str, list[float]] = {run: [] for run, _ in models}
    for condition in E4_LABELS:
        levels = sorted({lvl for c, lvl, _ in auc if c == condition}, key=float)
        for index, level in enumerate(levels):
            cells = []
            for run, _ in models:
                delta = 100 * (auc[(condition, level, run)] - clean[run])
                drops[run].append(delta)
                cells.append(f"{delta:+.1f}")
            body.append([E4_LABELS[condition] if index == 0 else "", level] + cells)
    body.append(["Mean change", ""] + [f"{float(np.mean(drops[run])):+.1f}" for run, _ in models])
    rules = [1] + [i for i in range(2, len(body) - 1) if body[i][0]] + [len(body) - 1]
    table("e4_robustness", "ll" + "r" * len(models), ["Corruption", "Level"] + [label for _, label in models],
          body, sorted(set(rules)))
    def delta(run: str, condition: str, level: str) -> float:
        return 100 * (auc[(condition, level, run)] - clean[run])
    mem, nomem = "ped2_pred_mem_e20_s2020", "ped2_pred_nomem_e20_s2020"
    macro("robustBlurMem", f"{delta(mem, 'blur', '5'):.1f}")
    macro("robustBlurNomem", f"{delta(nomem, 'blur', '5'):.1f}")
    macro("robustBrightMem", f"{delta(mem, 'brightness', '1.5'):.1f}")
    macro("robustBrightNomem", f"{delta(nomem, 'brightness', '1.5'):.1f}")
    macro("robustDarkMem", f"{delta(mem, 'brightness', '0.6'):.1f}")
    macro("robustDarkNomem", f"{delta(nomem, 'brightness', '0.6'):.1f}")
    macro("robustNoiseHighMem", f"{delta(mem, 'noise', '0.1'):.1f}")
    macro("robustNoiseHighNomem", f"{delta(nomem, 'noise', '0.1'):.1f}")
    macro("robustJpegLowMem", f"{delta(mem, 'jpeg', '20'):.1f}")
    macro("robustJpegLowNomem", f"{delta(nomem, 'jpeg', '20'):.1f}")
    macro("robustCells", len(drops[mem]))
    for run, name in ((mem, "MemTwenty"), (nomem, "NomemTwenty"), ("ped2_pred_mem_e2_s2020", "MemTwo"),
                      ("ped2_pred_nomem_e2_s2020", "NomemTwo"), ("ped2_pred_mem_aug_s2020", "Aug")):
        if run in drops:
            macro(f"robustMean{name}", f"{float(np.mean(drops[run])):.1f}")
            macro(f"robustWorst{name}", f"{min(drops[run]):.1f}")
    worse = sum(a < b for a, b in zip(drops[mem], drops[nomem]))
    macro("robustMemWorseCells", worse)
    if "ped2_pred_mem_aug_s2020" in drops:
        base, aug = drops["ped2_pred_mem_e2_s2020"], drops["ped2_pred_mem_aug_s2020"]
        macro("augCleanAuc", pct(clean["ped2_pred_mem_aug_s2020"]))
        macro("augCleanCost", f"{100 * (clean['ped2_pred_mem_aug_s2020'] - clean['ped2_pred_mem_e2_s2020']):+.2f}")
        macro("augBetterCells", sum(a > b for a, b in zip(aug, base)))
        per_condition = {}
        index = 0
        for condition in E4_LABELS:
            n = len({lvl for c, lvl, _ in auc if c == condition})
            per_condition[condition] = (float(np.mean(aug[index:index + n])), float(np.mean(base[index:index + n])))
            index += n
        for condition, name in (("brightness", "Bright"), ("noise", "Noise"), ("blur", "Blur"), ("jpeg", "Jpeg")):
            macro(f"aug{name}Mean", f"{per_condition[condition][0]:.1f}")
            macro(f"base{name}Mean", f"{per_condition[condition][1]:.1f}")
        # Absolute AUC under corruption, augmented vs baseline (both 2 epochs).
        absolute_aug = [clean["ped2_pred_mem_aug_s2020"] + d / 100 for d in aug]
        absolute_base = [clean["ped2_pred_mem_e2_s2020"] + d / 100 for d in base]
        macro("augAbsBetterCells", sum(a > b for a, b in zip(absolute_aug, absolute_base)))
        # The bright end: within (1.2) and beyond (1.5) the training range x[0.7, 1.3].
        component = {(r["condition"], r["level"], r["run"]): r for r in rows}
        for level, name in (("1.2", "Mid"), ("1.5", "High")):
            for run, who in (("ped2_pred_mem_aug_s2020", "Aug"), ("ped2_pred_mem_e2_s2020", "Base")):
                row = component[("brightness", level, run)]
                macro(f"bright{name}{who}Auc", pct(row["auc"]))
                macro(f"bright{name}{who}PsnrAuc", pct(row["auc_psnr_only"]))


RETRAIN = (("A2", "a2_memory_size", "Memory items $M$", "M"), ("A3", "a3_loss_weights", r"$\lambda_c=\lambda_s$", "Lam"),
           ("A6", "a6_temperature", r"Read temperature $\tau$", "Tau"))


@guarded(ABL / "A2.csv", ABL / "A3.csv", ABL / "A6.csv")
def retraining() -> None:
    """A2, A3, A6: one retrained Ped2 prediction model per setting (2 epochs, seed 2020)."""
    seeds = [float(r["frame_auc"]) for r in read_csv(ABL / "A8.csv") if r["seed"].isdigit() and r["memory"] == "True"]
    low, high = 100 * min(seeds), 100 * max(seeds)
    macro("seedBandLow", f"{low:.2f}")
    macro("seedBandHigh", f"{high:.2f}")
    outside = 0
    for tag, name, header, short in RETRAIN:
        rows = read_csv(ABL / f"{tag}.csv")
        body = []
        for r in rows:
            paper = "paper" in r["setting"]
            value = f"{float(r['value']):g}" + (" (paper)" if paper else "")
            dist = pct(r["auc_dist_only"]) if r["auc_dist_only"] else "--"
            body.append([value, bold_if(pct(r["auc"]), paper), pct(r["auc_psnr_only"]), dist, pct(r["macro_auc"])])
            if not paper and not low <= 100 * float(r["auc"]) <= high:
                outside += 1
        table(name, "lrrrr", [header, "Fused", "PSNR only", "Dist.\\ only", "Macro"], body)
        values = {f"{float(r['value']):g}": 100 * float(r["auc"]) for r in rows}
        best_key = max(values, key=values.get)
        worst_key = min(values, key=values.get)
        macro(f"retrain{short}Best", f"{values[best_key]:.2f}")
        macro(f"retrain{short}BestAt", best_key)
        macro(f"retrain{short}Worst", f"{values[worst_key]:.2f}")
        macro(f"retrain{short}WorstAt", worst_key)
        macro(f"retrain{short}Spread", f"{values[best_key] - values[worst_key]:.1f}")
        for r in rows:
            key = f"{float(r['value']):g}"
            word = {"0": "Zero", "0.01": "Hundredth", "0.1": "Tenth", "1": "One", "5": "Five", "10": "Ten",
                    "20": "Twenty", "50": "Fifty", "0.5": "Half"}[key]
            macro(f"retrain{short}{word}", f"{100 * float(r['auc']):.2f}")
            if r["auc_dist_only"]:
                macro(f"retrain{short}{word}Dist", f"{100 * float(r['auc_dist_only']):.1f}")
    macro("retrainOutsideSeedBand", outside)
    psnr_all = [100 * float(r["auc_psnr_only"]) for tag, *_ in RETRAIN for r in read_csv(ABL / f"{tag}.csv")]
    fused_all = [100 * float(r["auc"]) for tag, *_ in RETRAIN for r in read_csv(ABL / f"{tag}.csv")]
    macro("retrainPsnrMin", f"{min(psnr_all):.1f}")
    macro("retrainPsnrMax", f"{max(psnr_all):.1f}")
    macro("retrainFusedMin", f"{min(fused_all):.1f}")
    macro("retrainFusedMax", f"{max(fused_all):.1f}")
    macro("seedBandWidth", f"{high - low:.1f}")
    usage_path = ANALYSIS / "memory_ablation_usage.csv"
    if usage_path.is_file():
        usage = {r["setting"]: r for r in read_csv(usage_path)}
        for setting, name in (("A2 M=5", "MFive"), ("A2 M=10 (paper)", "Paper"), ("A2 M=20", "MTwenty"),
                              ("A2 M=50", "MFifty"), ("A3 lambda=0", "LamZero"), ("A3 lambda=0.01", "LamHundredth"),
                              ("A3 lambda=1", "LamOne"), ("A6 tau=0.1", "TauTenth")):
            r = usage[setting]
            macro(f"use{name}Items", int(float(r["items_used_over_1pct"])))
            macro(f"use{name}Busiest", pct(r["max_item_share"], 0))
            macro(f"use{name}Cos", f"{float(r['mean_offdiag_cosine']):.2f}")


@guarded(ABL / "recon_lr.csv")
def recon_lr() -> None:
    """Brief 7.1: reconstruction at 2e-4 against the paper's 2e-5 under the two-epoch budget."""
    rows = {r["run_name"]: r for r in read_csv(ABL / "recon_lr.csv")}
    pairs = (("ped2_recon_nomem_e2_s2020", "ped2_recon_nomem_lr2e4_s2020", "No memory", "Nomem"),
             ("ped2_recon_mem_e2_s2020", "ped2_recon_mem_lr2e4_s2020", "Memory", "Mem"))
    body = []
    for slow, fast, label, short in pairs:
        if slow not in rows or fast not in rows:
            continue
        a, b = float(rows[slow]["auc"]), float(rows[fast]["auc"])
        body.append([label, pct(a), pct(b), f"{100 * (b - a):+.2f}"])
        macro(f"reconLr{short}Slow", pct(a))
        macro(f"reconLr{short}Fast", pct(b))
        macro(f"reconLr{short}Change", f"{100 * (b - a):+.2f}")
    table("recon_lr", "lrrr", ["Ped2 reconstruction", r"lr $2\times10^{-5}$ (paper)", r"lr $2\times10^{-4}$",
                              r"$\Delta$"], body)
    if len(body) == 2:
        gain_slow = float(rows["ped2_recon_mem_e2_s2020"]["auc"]) - float(rows["ped2_recon_nomem_e2_s2020"]["auc"])
        gain_fast = (float(rows["ped2_recon_mem_lr2e4_s2020"]["auc"])
                     - float(rows["ped2_recon_nomem_lr2e4_s2020"]["auc"]))
        macro("reconLrGainSlow", f"{100 * gain_slow:+.2f}")
        macro("reconLrGainFast", f"{100 * gain_fast:+.2f}")


@guarded(ABL / "E12.csv")
def e12_ensemble() -> None:
    rows = read_csv(ABL / "E12.csv")
    summary = {r["run_name"]: float(r["auc"]) for r in read_csv(RESULTS / "summary.csv")}
    body = []
    for dataset in ("ped2", "avenue"):
        for memory in ("mem", "nomem"):
            pred = summary[f"{dataset}_pred_{memory}_e2_s2020"]
            recon = summary[f"{dataset}_recon_{memory}_e2_s2020"]
            fused = {float(r["prediction_weight"]): float(r["auc"]) for r in rows
                     if r["dataset"] == dataset and r["memory"] == memory}
            body.append([DATASET[dataset], "memory" if memory == "mem" else "no memory", pct(recon), pct(pred),
                         pct(fused[0.5]), bold_if(pct(fused[0.7]), fused[0.7] > pred)])
    table("e12_ensemble", "llrrrr",
          ["Dataset", "Memory", "Recon. only", "Pred. only", "Fused 0.5/0.5", "Fused 0.7/0.3"], body, [2])


@guarded(ABL / "E9_fp16.csv")
def e9_fp16() -> None:
    rows = read_csv(ABL / "E9_fp16.csv")
    body = [["memory" if "_mem_" in r["run_name"] else "no memory", pct(r["auc_fp32"]), pct(r["auc_fp16"]),
             f"{float(r['auc_change_points']):+.2f}", f"{float(r['max_abs_score_difference']):.3f}"] for r in rows]
    table("e9_fp16", "lrrrr", ["Model (Ped2, 20 ep.)", "fp32 AUC", "fp16 AUC", r"$\Delta$ (pts)",
                               r"max $|\Delta s|$"], body)
    mem = next(r for r in rows if "_mem_" in r["run_name"])
    macro("fpSixteenMemChange", f"{float(mem['auc_change_points']):+.2f}")
    macro("fpSixteenMemMaxDiff", f"{float(mem['max_abs_score_difference']):.2f}")


@guarded(ANALYSIS / "online_price.csv")
def online_price() -> None:
    rows = read_csv(ANALYSIS / "online_price.csv")
    body = [[DATASET[r["dataset"]], pct(r["auc_offline_minmax"]), pct(r["auc_offline_minmax_ema"]),
             pct(r["auc_online_calibrated"]), pct(r["auc_online_calibrated_ema"]),
             f"{-float(r['online_price_points']):+.2f}", pct(r["fraction_scores_clipped"], 1)] for r in rows]
    table("online_price", "lrrrrrr",
          ["Dataset", "Offline min-max", "+ EMA", "Online calibrated", "+ EMA", r"$\Delta$ online", r"Clipped \%"],
          body)
    for r in rows:
        name = _RUN_WORDS[r["dataset"]]
        macro(f"online{name}Offline", pct(r["auc_offline_minmax"]))
        macro(f"online{name}Online", pct(r["auc_online_calibrated_ema"]))
        macro(f"online{name}Price", f"{-float(r['online_price_points']):+.2f}")
        macro(f"online{name}Clipped", pct(r["fraction_scores_clipped"], 1))


@guarded(ANALYSIS / "operating_curve.csv")
def operating() -> None:
    rows = read_csv(ANALYSIS / "operating_curve.csv")
    body, rules = [], []
    for dataset in ("ped2", "avenue"):
        subset = [r for r in rows if r["dataset"] == dataset]
        if body:
            rules.append(len(body))
        for r in subset:
            latency = r.get("mean_alert_latency_s") or ""
            body.append([
                DATASET[dataset], f"P{float(r['threshold_percentile']):g}", f"{float(r['persistence_seconds']):g}",
                r["alerts"], f"{r['events_detected']}/{r['events']}", r["false_alarms"],
                f"{float(r['normal_hours']) * 3600:.0f}", f"{float(r['false_alarms_per_hour']):.0f}",
                f"{float(latency):.2f}" if latency else "--",
            ])
    main_rows = [row for row in body if row[2] == "0.5"]
    table("operating_main", "llrrrrrrr",
          ["Data", "Thr.", "Pers. (s)", "Alerts", "Events", "FA", "Normal (s)", "FA/h", "Latency (s)"],
          main_rows, [next(i for i, row in enumerate(main_rows) if row[0] == "Avenue")])
    table("operating", "llrrrrrrr",
          ["Data", "Thr.", "Pers. (s)", "Alerts", "Events", "FA", "Normal (s)", "FA/h", "Latency (s)"],
          body, rules)

    def pick(dataset: str, percentile: float, persistence: float) -> dict[str, str]:
        return next(r for r in rows if r["dataset"] == dataset and float(r["threshold_percentile"]) == percentile
                    and float(r["persistence_seconds"]) == persistence)

    for dataset in ("ped2", "avenue"):
        name = _RUN_WORDS[dataset]
        default = pick(dataset, 99.5, 0.5)
        loose = pick(dataset, 90.0, 0.5)
        middle = pick(dataset, 95.0, 0.5)
        macro(f"op{name}MiddleDetected", middle["events_detected"])
        macro(f"op{name}MiddleFa", middle["false_alarms"])
        macro(f"op{name}Events", default["events"])
        macro(f"op{name}DefaultDetected", default["events_detected"])
        macro(f"op{name}DefaultFa", default["false_alarms"])
        macro(f"op{name}LooseDetected", loose["events_detected"])
        macro(f"op{name}LooseFa", loose["false_alarms"])
        macro(f"op{name}NormalSeconds", f"{float(default['normal_hours']) * 3600:.0f}")


@guarded(ANALYSIS / "speed_table.csv")
def speed() -> None:
    rows = read_csv(ANALYSIS / "speed_table.csv")
    body = [[tex_escape(r["setting"]), "CPU" if "Intel" in r["device_name"] else "RTX 4050 (laptop)",
             f"{float(r['ms_per_frame']):.1f}", f"{float(r['fps']):.1f}"] for r in rows]
    table("speed", "llrr", ["Setting", "Device", "ms/frame", "frames/s"], body)
    by = {r["setting"]: float(r["fps"]) for r in rows}
    macro("fpsMemFp", f"{by['PyTorch fp32, memory']:.1f}")
    macro("fpsMemHalf", f"{by['PyTorch fp16 autocast, memory']:.1f}")
    macro("fpsNomemFp", f"{by['PyTorch fp32, no memory']:.1f}")
    macro("fpsNomemBest", f"{by['PyTorch fp16 + channels_last, no memory']:.1f}")
    macro("fpsCpu", f"{by['PyTorch fp32 CPU (demo fallback), memory']:.1f}")
    macro("fpsOnnx", f"{by['ONNX Runtime CPU, memory']:.1f}")
    macro("fpsEndToEnd", f"{by['End-to-end streaming pipeline, memory']:.1f}")
    macro("halfSpeedup", f"{by['PyTorch fp16 autocast, memory'] / by['PyTorch fp32, memory']:.1f}")
    ms = {r["setting"]: float(r["ms_per_frame"]) for r in rows}
    macro("msMemFp", f"{ms['PyTorch fp32, memory']:.1f}")
    macro("msEndToEnd", f"{ms['End-to-end streaming pipeline, memory']:.0f}")


@guarded(ANALYSIS / "minmax_artefact.csv")
def minmax() -> None:
    rows = read_csv(ANALYSIS / "minmax_artefact.csv")
    label = {"ped2_pred_mem_e2_s2020": ("memory", 2), "ped2_pred_nomem_e2_s2020": ("no memory", 2),
             "ped2_pred_mem_e20_s2020": ("memory", 20), "ped2_pred_nomem_e20_s2020": ("no memory", 20)}
    body = [[label[r["run_name"]][1], label[r["run_name"]][0], pct(r["auc_all_videos"]),
             pct(r["auc_two_class_videos_only"]),
             f"{100 * (float(r['auc_two_class_videos_only']) - float(r['auc_all_videos'])):+.2f}",
             pct(r["share_single_class_frames_below_median_normal"], 1)]
            for r in sorted(rows, key=lambda r: (label[r["run_name"]][1], label[r["run_name"]][0]))]
    table("minmax", "llrrrr", ["Epochs", "Model", "All videos", "Two-class videos", r"$\Delta$",
                               r"Single-class frames $<$ median normal (\%)"], body, [2])
    costs = [100 * (float(r["auc_two_class_videos_only"]) - float(r["auc_all_videos"])) for r in rows]
    macro("minmaxCostMin", f"{min(costs):.1f}")
    macro("minmaxCostMax", f"{max(costs):.1f}")
    macro("minmaxVideos", rows[0]["single_class_videos"].replace(" ", ", "))
    macro("minmaxFrames", rows[0]["single_class_frames"])


@guarded(RESULTS / "alert_metrics_ped2_e20.csv")
def alerts_per_video() -> None:
    rows = read_csv(RESULTS / "alert_metrics_ped2_e20.csv")
    body = [[r["video"], r["alert_count"], f"{r['events_detected']}/{r['events']}", r["false_alarms"],
             f"{float(r['normal_hours']) * 3600:.1f}"] for r in rows]
    table("alerts_per_video", "lrrrr", ["Video", "Alerts", "Events", "False alarms", "Normal footage (s)"], body)


@guarded(ANALYSIS / "memory_stats.json", ANALYSIS / "memory_query_distances.npz")
def memory_stats() -> None:
    stats = json.loads((ANALYSIS / "memory_stats.json").read_text(encoding="utf-8"))
    macro("memItemsUsed", stats["items_used_2_epochs"])
    macro("memItemsTotal", stats["num_items"])
    usage = sorted(stats["usage_percent_normal"], reverse=True)
    macro("memTopShare", f"{usage[0]:.1f}")
    macro("memSecondShare", f"{usage[1]:.1f}")
    macro("memThirdShare", f"{usage[2]:.1f}")
    # index/share pairs for TikZ \foreach (the viva guidebook cover draws them to scale)
    macro("memUsageList", ",".join(f"{i}/{share:.2f}" for i, share in enumerate(stats["usage_percent_normal"])))
    macro("memMedianNormal", f"{stats['median_nearest_item_distance_normal']:.1e}")
    macro("memMedianAbnormal", f"{stats['median_nearest_item_distance_abnormal']:.1e}")
    macro("memOffDiagTwo", f"{stats['mean_off_diagonal_cosine']['2_epochs']:.2f}")
    macro("memOffDiagTwenty", f"{stats['mean_off_diagonal_cosine']['20_epochs']:.2f}")
    distances = np.load(ANALYSIS / "memory_query_distances.npz")
    macro("memQueryCount", f"{distances['normal'].size + distances['abnormal'].size:,}".replace(",", "{,}"))


@guarded(RESULTS / "calibration_ped2_e20.json")
def calibration() -> None:
    payload = json.loads((RESULTS / "calibration_ped2_e20.json").read_text(encoding="utf-8"))
    macro("calDistHigh", f"{payload['distance_high']:.1e}")
    macro("calPsnrLow", f"{payload['psnr_low']:.2f}")
    macro("calPsnrHigh", f"{payload['psnr_high']:.2f}")
    macro("calThreshold", f"{payload['threshold']:.3f}")
    macro("calVideos", ", ".join(payload["source_videos"]))


@guarded(Path("data") / "frame_labels_ped2.npy", Path("data") / "frame_labels_avenue.npy")
def datasets() -> None:
    """Label balance of the test sets, from the frame-level label files."""
    for dataset in ("ped2", "avenue"):
        label_file = Path("data") / f"frame_labels_{dataset}.npy"
        if not label_file.is_file():
            _missing.append(label_file.as_posix())
            continue
        labels = np.load(label_file).ravel()
        macro(f"frames{_RUN_WORDS[dataset]}", f"{labels.size:,}".replace(",", "{,}"))
        macro(f"abnormalShare{_RUN_WORDS[dataset]}", f"{100 * labels.mean():.0f}")


@guarded(RESULTS / "summary.csv")
def training_runs() -> None:
    body = []
    for row in read_csv(RESULTS / "summary.csv"):
        info_path = RESULTS / row["run_name"] / "run_info.json"
        if not info_path.is_file():
            continue
        info = json.loads(info_path.read_text(encoding="utf-8"))
        config = info.get("config", {})
        body.append([tex_escape(row["run_name"]), row["configured_epochs"], f"{float(config.get('lr', 0)):.0e}",
                     f"{float(info['train_seconds']) / 60:.1f}", info.get("git_commit", "")[:7]])
    table("training_runs", "lrrrl", ["Run", "Epochs", "LR", "Train (min)", "Commit"], body)
    total = sum(float(row[3]) for row in body)
    macro("trainTotalHours", f"{total / 60:.1f}")
    macro("trainRunCount", len(body))


@guarded(RESULTS / "ped2_pred_mem_e20_s2020" / "train_log.csv")
def memory_usage() -> None:
    """Busiest-item share over the last epoch of the 20-epoch memory run (training log)."""
    rows = read_csv(RESULTS / "ped2_pred_mem_e20_s2020" / "train_log.csv")
    shares = [float(r["max_item_share"]) for r in rows
              if r["epoch"] == "20" and r.get("max_item_share") not in (None, "")]
    macro("itemShareLast", f"{mean(shares):.2f}")


@guarded(RESULTS / "ped2_pred_mem_e20_s2020" / "train_log.csv",
         RESULTS / "ped2_pred_nomem_e20_s2020" / "train_log.csv")
def loss_ratio() -> None:
    """Last-epoch mean loss of the 20-epoch memory run over the no-memory run.

    The total loss of the memory run includes the compactness and separateness
    terms, so the prediction term alone is reported next to it for a fair comparison.
    """
    def last_epoch_mean(run: str, column: str) -> float:
        rows = read_csv(RESULTS / run / "train_log.csv")
        return mean(float(r[column]) for r in rows if r["epoch"] == "20" and r.get(column))

    for column, name in (("loss", "lossRatioTotal"), ("reconstruction", "lossRatioPred")):
        ratio = (last_epoch_mean("ped2_pred_mem_e20_s2020", column)
                 / last_epoch_mean("ped2_pred_nomem_e20_s2020", column))
        macro(name, f"{ratio:.0f}" if ratio >= 10 else f"{ratio:.1f}")


@guarded(RESULTS / "ped2_pred_mem_e20_s2020" / "scores.npz")
def cover_curve() -> None:
    """Per-frame score of one Ped2 test video for the cover, chosen by a fixed rule:
    the two-class video with the highest per-video AUC (20-epoch memory model)."""
    from sklearn.metrics import roc_auc_score

    archive = np.load(RESULTS / "ped2_pred_mem_e20_s2020" / "scores.npz")
    videos = sorted(k.split("__")[0] for k in archive.files if k.endswith("__score"))
    labels, offset, best_video, best_auc, best = archive["labels"], 0, None, -1.0, None
    for video in videos:
        score = archive[f"{video}__score"]
        label = labels[offset:offset + len(score)]
        offset += len(score)
        if 0 < label.sum() < len(label):
            auc = roc_auc_score(label, score)
            if auc > best_auc:
                best_video, best_auc, best = video, auc, (score, label)
    if offset != len(labels):
        raise ValueError("Per-video score lengths do not add up to the label array.")
    score, label = best
    lines = ["frame score label"] + [f"{i} {v:.4f} {int(y)}" for i, (v, y) in enumerate(zip(score, label))]
    (OUT / "cover_curve.dat").write_text("\n".join(lines) + "\n", encoding="utf-8")
    macro("coverVideo", best_video)
    macro("coverAuc", pct(best_auc, 1))
    # Three real frames of the same video for the cover, chosen by a fixed rule: one a third of the way into
    # the normal part, one just after the anomaly starts, and the frame with the highest score. Score index i
    # is the prediction of frame i + 4 (four input frames per window).
    first = int(np.argmax(label > 0))
    picks = {"A": first // 3, "B": min(first + 8, len(score) - 1), "C": int(np.argmax(score))}
    frames = Path("dataset/ped2/testing/frames") / best_video
    from PIL import Image
    for tag, index in picks.items():
        macro(f"coverIndex{tag}", index)
        macro(f"coverFrame{tag}", index + 4)
        macro(f"coverScore{tag}", f"{score[index]:.2f}")
        macro(f"coverTruth{tag}", "abnormal" if label[index] else "normal")
        source = frames / f"{index + 4:04d}.png"
        if not source.is_file():
            _missing.append(source.as_posix())
            continue
        image = Image.open(source).convert("L").convert("RGB")
        if label[index]:
            _draw_truth_box(image, best_video, index + 4)
        image.save(Path("report/figures") / f"cover_{tag.lower()}.png", optimize=True)


def _draw_truth_box(image: Any, video: str, frame: int) -> None:
    """Outline the ground-truth anomaly (bounding box of the Ped2 pixel mask) in the no-memory orange."""
    from PIL import Image, ImageDraw

    folder = Path("dataset/raw/ped2_source").rglob(f"Test{int(video):03d}_gt")
    folder = next(folder, None)
    if folder is None:
        return
    masks = sorted(folder.glob("*.bmp"), key=lambda q: int("".join(c for c in q.stem if c.isdigit())))
    mask = np.array(Image.open(masks[frame]).convert("L").resize(image.size, Image.NEAREST)) > 0
    if not mask.any():
        return
    ys, xs = np.nonzero(mask)
    ImageDraw.Draw(image).rectangle([xs.min() - 4, ys.min() - 4, xs.max() + 4, ys.max() + 4],
                                    outline=(244, 114, 48), width=3)


@guarded(ANALYSIS / "localisation_ped2.csv")
def localisation() -> None:
    """Brief 11.3 localisation metrics against the Ped2 pixel masks."""
    rows = read_csv(ANALYSIS / "localisation_ped2.csv")
    reference = rows[0]
    default = [r for r in rows if r["threshold_percentile"] and float(r["threshold_percentile"]) == 99.5
               and float(r["persistence_seconds"]) == 0.5]
    every = next(r for r in default if r["frame_set"].startswith("every"))
    peak = next(r for r in default if r["frame_set"].startswith("peak"))
    loose = [r for r in rows if r["threshold_percentile"] and float(r["threshold_percentile"]) == 90.0
             and float(r["persistence_seconds"]) == 0.5 and r["frame_set"].startswith("every")][0]
    body = []
    for label, row in (("Every frame inside an alert, P99.5, 0.5 s", every),
                       ("Peak (cropped) frame of each alert, P99.5, 0.5 s", peak),
                       ("Every frame inside an alert, P90, 0.5 s", loose),
                       ("All ground-truth abnormal frames (reference)", reference)):
        body.append([label, row["frames"], pct(row["confident_rate"], 1), pct(row["hit_rate"], 1),
                     pct(row["iou03_rate"], 1), f"{float(row['mean_iou']):.2f}"])
    table("localisation", ">{\\raggedright\\arraybackslash}p{5.0cm}rrrrr", ["Frames evaluated", "$n$", "Confident (\\%)", "Hit (\\%)",
                                       "IoU$\\ge$0.3 (\\%)", "Mean IoU"], body, midrules=[3])
    macro("locAlerts", every["alerts"])
    macro("locFrames", every["frames"])
    macro("locConfident", pct(every["confident_rate"], 1))
    macro("locHit", pct(every["hit_rate"], 1))
    macro("locIou", pct(every["iou03_rate"], 1))
    macro("locPeakHits", round(float(peak["hit_rate"]) * int(peak["frames"])))
    macro("locPeakIouHits", round(float(peak["iou03_rate"]) * int(peak["frames"])))
    macro("locPeakFrames", peak["frames"])
    macro("locRefFrames", f"{int(reference['frames']):,}".replace(",", "{,}"))
    macro("locRefHit", pct(reference["hit_rate"], 1))
    macro("locRefIou", pct(reference["iou03_rate"], 1))
    macro("locLooseFrames", loose["frames"])
    macro("locLooseHit", pct(loose["hit_rate"], 1))
    macro("locLooseIou", pct(loose["iou03_rate"], 1))
    avenue_path = ANALYSIS / "localisation_avenue.csv"
    if avenue_path.is_file():
        rows_a = read_csv(avenue_path)
        ref_a = rows_a[0]
        default_a = [r for r in rows_a if r["threshold_percentile"] and float(r["threshold_percentile"]) == 99.5
                     and float(r["persistence_seconds"]) == 0.5]
        every_a = next(r for r in default_a if r["frame_set"].startswith("every"))
        peak_a = next(r for r in default_a if r["frame_set"].startswith("peak"))
        loose_a = [r for r in rows_a if r["threshold_percentile"] and float(r["threshold_percentile"]) == 90.0
                   and float(r["persistence_seconds"]) == 0.5 and r["frame_set"].startswith("every")][0]
        avenue_body = []
        for label, row in (("Every frame inside an alert, P99.5, 0.5 s", every_a),
                           ("Peak (cropped) frame of each alert, P99.5, 0.5 s", peak_a),
                           ("Every frame inside an alert, P90, 0.5 s", loose_a),
                           ("All ground-truth abnormal frames (reference)", ref_a)):
            avenue_body.append([label, f"{int(row['frames']):,}".replace(",", "{,}"), pct(row["confident_rate"], 1),
                                pct(row["hit_rate"], 1), pct(row["iou03_rate"], 1), f"{float(row['mean_iou']):.2f}"])
        table("localisation", ">{\\raggedright\\arraybackslash}p{5.0cm}rrrrr", ["Frames evaluated", "$n$", "Confident (\\%)", "Hit (\\%)",
                                           "IoU$\\ge$0.3 (\\%)", "Mean IoU"],
              [[r"\multicolumn{6}{l}{\textit{UCSD Ped2, 20-epoch model}}"]] + body
              + [[r"\multicolumn{6}{l}{\textit{CUHK Avenue, 2-epoch model}}"]] + avenue_body,
              midrules=[5])
        macro("locAvAlerts", every_a["alerts"])
        macro("locAvFrames", every_a["frames"])
        macro("locAvHit", pct(every_a["hit_rate"], 1))
        macro("locAvIou", pct(every_a["iou03_rate"], 1))
        macro("locAvMeanIou", f"{float(every_a['mean_iou']):.2f}")
        macro("locAvRefFrames", f"{int(ref_a['frames']):,}".replace(",", "{,}"))
        macro("locAvRefHit", pct(ref_a["hit_rate"], 1))
        macro("locAvRefIou", pct(ref_a["iou03_rate"], 1))
        macro("locAvLooseHit", pct(loose_a["hit_rate"], 1))
        macro("locAvLooseFrames", f"{int(loose_a['frames']):,}".replace(",", "{,}"))
        macro("locAvPeakHits", round(float(peak_a["hit_rate"]) * int(peak_a["frames"])))
        macro("locAvPeakFrames", peak_a["frames"])


PAIR_LABELS = {
    "ped2_pred_mem_e2_s2020": "Ped2 pred, 2 ep, seed 2020", "ped2_pred_mem_s2021": "Ped2 pred, 2 ep, seed 2021",
    "ped2_pred_mem_s2022": "Ped2 pred, 2 ep, seed 2022", "ped2_pred_mem_e20_s2020": "Ped2 pred, 20 ep",
    "ped2_recon_mem_e2_s2020": "Ped2 recon, 2 ep", "avenue_pred_mem_e2_s2020": "Avenue pred, 2 ep",
    "avenue_recon_mem_e2_s2020": "Avenue recon, 2 ep",
}


@guarded(ANALYSIS / "bootstrap_auc.csv", ANALYSIS / "bootstrap_gain.csv")
def bootstrap() -> None:
    """Video-level bootstrap: 95 % intervals of each AUC and of each memory gain."""
    auc = {r["run_name"]: r for r in read_csv(ANALYSIS / "bootstrap_auc.csv")}
    gains = {r["memory_run"]: r for r in read_csv(ANALYSIS / "bootstrap_gain.csv")}
    body = []
    for run, label in PAIR_LABELS.items():
        g, partner = gains[run], gains[run]["no_memory_run"]

        def interval(row: dict[str, str]) -> str:
            return f"{pct(row['auc'], 1)} [{pct(row['ci_low'], 1)}, {pct(row['ci_high'], 1)}]"

        gain = f"{100 * float(g['gain']):+.1f}"
        ci = f"[{100 * float(g['ci_low']):+.1f}, {100 * float(g['ci_high']):+.1f}]".replace("-", "\\textminus{}")
        body.append([label, interval(auc[partner]), interval(auc[run]), gain, ci,
                     f"{100 * float(g['share_of_resamples_memory_better']):.1f}"])
    table("bootstrap", "lrrrrr", ["Configuration", "No memory", "Memory", r"$\Delta$", r"95\,\% CI of $\Delta$",
                                   r"Mem.\ better (\%)"], body, midrules=[4])
    macro("bootResamples", f"{int(next(iter(auc.values()))['resamples']):,}".replace(",", "{,}"))
    excludes_zero = [r for r in PAIR_LABELS if float(gains[r]["ci_low"]) > 0 or float(gains[r]["ci_high"]) < 0]
    positive = [r for r in excludes_zero if float(gains[r]["gain"]) > 0]
    macro("bootSignificant", len(excludes_zero))
    macro("bootSignificantPositive", len(positive))
    macro("bootPairs", len(PAIR_LABELS))
    main_gain = gains["ped2_pred_mem_e2_s2020"]
    macro("bootMainLow", f"{100 * float(main_gain['ci_low']):.1f}")
    macro("bootMainHigh", f"{100 * float(main_gain['ci_high']):.1f}")
    widths = [100 * (float(r["ci_high"]) - float(r["ci_low"])) for r in auc.values() if r["dataset"] == "ped2"]
    macro("bootPedWidthMin", f"{min(widths):.1f}")
    macro("bootPedWidthMax", f"{max(widths):.1f}")


@guarded(ANALYSIS / "persistence_claim.csv", ANALYSIS / "event_latency.csv")
def persistence_claim() -> None:
    """Brief 11.2: does persistence cut false alarms at equal event recall? Plus event latency at the default."""
    rows = [r for r in read_csv(ANALYSIS / "persistence_claim.csv") if r["dataset"] == "avenue"]
    columns = ["min_false_alarms_0s", "min_false_alarms_0.3s", "min_false_alarms_0.5s", "min_false_alarms_1s"]
    body = [[f"{float(r['recall_at_least']):.0%}".replace("%", r"\,\%")] + [r[c] for c in columns] for r in rows]
    table("persistence_claim", "lrrrr", [r"Event recall $\ge$", "No persistence", "0.3 s", "0.5 s", "1 s"], body)
    at80 = next(r for r in rows if float(r["recall_at_least"]) == 0.8)
    macro("persistNoneFa", at80[columns[0]])
    macro("persistHalfFa", at80[columns[2]])
    macro("persistOneFa", at80[columns[3]])
    ped2 = [r for r in read_csv(ANALYSIS / "persistence_claim.csv") if r["dataset"] == "ped2"]
    macro("persistPedMaxRecall", f"{100 * max(float(r['recall_at_least']) for r in ped2 if r[columns[0]]):.0f}")
    events = read_csv(ANALYSIS / "event_latency.csv")
    for dataset, name in (("ped2", "Ped"), ("avenue", "Avenue")):
        sub = [r for r in events if r["dataset"] == dataset]
        hit = [float(r["latency_seconds"]) for r in sub if r["detected"] == "True"]
        macro(f"lat{name}Events", len(sub))
        macro(f"lat{name}Detected", len(hit))
        macro(f"lat{name}Median", f"{float(np.median(hit)):.1f}")
        macro(f"lat{name}Max", f"{max(hit):.1f}")
        macro(f"lat{name}Persist", f"{float(sub[0]['persistence_seconds']):.2f}")
        missed = [float(r["event_seconds"]) for r in sub if r["detected"] == "False"]
        macro(f"lat{name}MissedMeanLength", f"{float(np.mean(missed)):.1f}")


@guarded(ANALYSIS / "memory_query_space.json")
def memory_query() -> None:
    """E3 at the anomaly itself: queries inside the ground-truth mask against position-matched normal controls."""
    data = json.loads((ANALYSIS / "memory_query_space.json").read_text(encoding="utf-8"))
    normal, abnormal = data["mean_one_minus_cos_normal"], data["mean_one_minus_cos_abnormal_region"]
    macro("mqPairs", f"{data['pairs']:,}".replace(",", "{,}"))
    macro("mqNormal", f"{normal * 1e5:.1f}")
    macro("mqAbnormal", f"{abnormal * 1e5:.1f}")
    macro("mqRatio", f"{abnormal / normal:.1f}")
    macro("mqNearestAuc", pct(data["nearest_item_distance_auc"], 1))
    macro("mqProbeAuc", pct(data["linear_probe_auc_5fold"], 1))
    macro("mqItemsUsed", data["items_used_over_1pct"])
    macro("mqAttnMin", f"{data['attention_min']:.3f}")
    macro("mqAttnMax", f"{data['attention_max']:.3f}")
    macro("mqAttnVideo", data["attention_frame"][0])
    macro("mqAttnFrame", data["attention_frame"][1])
    usage = sorted(data["usage"], reverse=True)
    macro("mqTopShare", pct(usage[0], 0))
    macro("mqSecondShare", pct(usage[1], 0))


@guarded(ANALYSIS / "label_sensitivity_avenue.csv")
def label_sensitivity() -> None:
    """Avenue AUC under the official labels against labels derived from the CUHK pixel masks."""
    rows = read_csv(ANALYSIS / "label_sensitivity_avenue.csv")
    names = {"avenue_pred_mem_e2_s2020": "Prediction, memory", "avenue_pred_nomem_e2_s2020": "Prediction, no memory",
             "avenue_recon_mem_e2_s2020": "Reconstruction, memory",
             "avenue_recon_nomem_e2_s2020": "Reconstruction, no memory"}
    body = [[names[r["run"]], r["frames_relabelled"], f"{float(r['auc_official']):.2f}",
             f"{float(r['auc_mask_labels']):.2f}", f"{float(r['difference']):+.2f}"] for r in rows]
    table("label_sensitivity", "lrrrr", ["Avenue model", "Frames relabelled", "Official labels", "Mask labels",
                                         r"$\Delta$"], body)
    diffs = [float(r["difference"]) for r in rows]
    macro("labelSensMin", f"{min(diffs):.1f}")
    macro("labelSensMax", f"{max(diffs):.1f}")
    macro("labelSensFrames", max(int(r["frames_relabelled"]) for r in rows))
    by = {r["run"]: float(r["auc_mask_labels"]) - 0 for r in rows}
    off = {r["run"]: float(r["auc_official"]) for r in rows}
    macro("labelSensPredGainOfficial", f"{off['avenue_pred_mem_e2_s2020'] - off['avenue_pred_nomem_e2_s2020']:.1f}")
    macro("labelSensPredGainMask", f"{by['avenue_pred_mem_e2_s2020'] - by['avenue_pred_nomem_e2_s2020']:.1f}")


WORKFLOW_ROLE = {
    "ci": "Ruff, the CPU test suite on Python 3.10 and 3.11, web tests and build, \\file{dvc.yaml} in sync",
    "api": "build the API image, score a clip over HTTP, push to GitHub Container Registry",
    "models": "registry schema; download every production release, verify SHA-256, run it",
    "data-sources": "every pinned dataset source still online and unchanged",
    "security": "CodeQL, dependency review, \\texttt{pip-audit}",
    "pages": "fetch and verify the ONNX models, test and build the web app, publish to GitHub Pages",
    "release": "release notes for version tags",
}


def system() -> None:
    """Engineering facts: pipeline, registry, workflows, tests, ONNX export and its agreement with PyTorch."""
    import yaml

    stages = yaml.safe_load(Path("dvc.yaml").read_text(encoding="utf-8"))["stages"]
    lock = Path("dvc.lock")
    locked = yaml.safe_load(lock.read_text(encoding="utf-8")).get("stages", {}) if lock.is_file() else {}
    macro("sysStages", len(stages))
    macro("sysStagesLocked", len(locked))
    macro("sysRuns", len(yaml.safe_load(Path("pipeline/runs.yaml").read_text(encoding="utf-8"))["runs"]))

    models = yaml.safe_load(Path("models/registry.yaml").read_text(encoding="utf-8"))["models"]
    macro("sysVersions", len(models))
    for stage in ("production", "candidate", "archived"):
        macro(f"sys{stage.capitalize()}", sum(m["stage"] == stage for m in models))
    order = {"production": 0, "candidate": 1}
    shown = sorted((m for m in models if m["stage"] in order), key=lambda m: (order[m["stage"]], m["name"], m["version"]))
    table("registry", "llllrl", ["Model", "Version", "Stage", "Trained on", "AUC (\\%)", "Checkpoint SHA-256"],
          [[tex_escape(m["name"]), m["version"], m["stage"],
            f"{DATASET[m['dataset']]}, {m['training']['epochs']} ep.", pct(m["metrics"]["auc"]),
            rf"\texttt{{{m['checkpoint']['sha256'][:12]}}}"] for m in shown])
    onnx = next(m["onnx"] for m in models if m["stage"] == "production" and "onnx" in m and m["dataset"] == "ped2")
    macro("sysOnnxMegabytes", f"{onnx['bytes'] / 2**20:.0f}")

    data = yaml.safe_load(Path("data/registry.yaml").read_text(encoding="utf-8"))["datasets"]
    for name, entry in data.items():
        key = {"ped2": "Ped", "avenue": "Avenue"}.get(name, name.capitalize())
        macro(f"sysData{key}Version", entry["version"])
        macro(f"sysData{key}Hash", rf"\texttt{{{entry['content_sha256'][:12]}}}")

    rows = []
    for path in sorted(Path(".github/workflows").glob("*.yml")):
        spec = yaml.safe_load(path.read_text(encoding="utf-8"))
        triggers = spec.get("on", spec.get(True, {}))
        words = {"push": "push", "pull_request": "pull request", "schedule": "weekly", "workflow_dispatch": "manual",
                 "release": "release", "workflow_run": "after another workflow"}
        rows.append([rf"\texttt{{{path.name}}}", ", ".join(dict.fromkeys(words.get(t, t) for t in triggers)),
                     WORKFLOW_ROLE.get(path.stem, "")])
    table("workflows", "@{}l>{\\raggedright}p{3.3cm}>{\\raggedright\\arraybackslash}p{7.9cm}@{}", ["Workflow", "Runs on", "Does"], rows)
    macro("sysWorkflows", len(rows))

    python_tests = sum(len(re.findall(r"^\s*def test_", f.read_text(encoding="utf-8"), re.M))
                       for f in Path("tests").rglob("test_*.py"))
    web_tests = sum(len(re.findall(r"^\s*(?:it|test)\(", f.read_text(encoding="utf-8"), re.M))
                    for f in Path("web/src").rglob("*.test.ts"))
    macro("sysPythonTests", python_tests)
    macro("sysWebTests", web_tests)

    # The in-browser demo's reference scores come from the ONNX export (onnxruntime, CPU); the
    # logged scores come from PyTorch. Same model, same frames: compare their PSNR.
    for name, run in (("ped2", "ped2_pred_mem_e20_s2020"), ("avenue", "avenue_pred_mem_e2_s2020")):
        sample_path = Path("web/public/samples") / name / "sample.json"
        scores = RESULTS / run / "scores.npz"
        if not (sample_path.is_file() and scores.is_file()):
            _missing.append(sample_path.as_posix())
            continue
        sample = json.loads(sample_path.read_text(encoding="utf-8"))
        psnr = np.load(scores)[f"{sample['video']}__psnr"]
        offset = sample["first_frame"] - sample["window"]
        gaps = [abs(r["psnr"] - psnr[r["frame"] + offset]) for r in sample["reference"]]
        key = {"ped2": "Ped", "avenue": "Avenue"}[name]
        macro(f"sysOnnx{key}Frames", len(gaps))
        macro(f"sysOnnx{key}Video", sample["video"])
        macro(f"sysOnnx{key}MaxGap", f"{max(gaps):.3f}")


SECTIONS = (cover_curve, memory_usage, loss_ratio, training_runs, headline, a1_memory, a8_seeds, a4_lambda, a9_decomposition, a5_policy, a7_distance, a10_epochs, a10_long,
            e1_local, e2_smoothing, e4_robustness, e12_ensemble, e9_fp16, online_price, operating, speed,
            minmax, alerts_per_video, memory_stats, calibration, datasets, localisation,
            bootstrap, persistence_claim, memory_query, label_sensitivity, retraining, recon_lr, system)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for section in SECTIONS:
        section()
    header = "% Generated by scripts/make_report_assets.py from results/. Do not edit by hand.\n"
    body = "".join(rf"\newcommand{{\{name}}}{{{value}}}" + "\n" for name, value in sorted(_macros.items()))
    (OUT / "numbers.tex").write_text(header + body, encoding="utf-8")
    print(f"wrote {len(_macros)} macros and {len(list(OUT.glob('tab_*.tex')))} tables to {OUT}")
    if _missing:
        print("missing inputs (tables replaced by a visible notice):")
        for path in sorted(set(_missing)):
            print("  ", path)


if __name__ == "__main__":
    main()
