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
              "s2022": "SeedC", "pilot": "Pilot"}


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


@guarded(ABL / "E4.csv")
def e4_robustness() -> None:
    rows = read_csv(ABL / "E4.csv")
    summary = {r["run_name"]: float(r["auc"]) for r in read_csv(RESULTS / "summary.csv")}
    clean = {"mem": summary["ped2_pred_mem_e20_s2020"], "nomem": summary["ped2_pred_nomem_e20_s2020"]}
    labels = {"noise": r"Gaussian noise $\sigma=0.05$", "brightness": r"Brightness $\times 1.25$",
              "blur": r"Gaussian blur $k=5$", "jpeg": "JPEG quality 30"}
    body = [["Clean", pct(clean["nomem"]), "", pct(clean["mem"]), ""]]
    for condition in labels:
        values = {("nomem" if "nomem" in r["run"] else "mem"): float(r["auc"]) for r in rows
                  if r["condition"] == condition}
        body.append([labels[condition],
                     pct(values["nomem"]), f"{100 * (values['nomem'] - clean['nomem']):+.2f}",
                     pct(values["mem"]), f"{100 * (values['mem'] - clean['mem']):+.2f}"])
    deltas = {}
    for r in rows:
        key = ("nomem" if "nomem" in r["run"] else "mem", r["condition"])
        deltas[key] = 100 * (float(r["auc"]) - clean[key[0]])
    macro("robustBlurMem", f"{deltas[('mem', 'blur')]:.1f}")
    macro("robustBlurNomem", f"{deltas[('nomem', 'blur')]:.1f}")
    macro("robustBrightMem", f"{deltas[('mem', 'brightness')]:.1f}")
    table("e4_robustness", "lrrrr", ["Condition", "No memory", r"$\Delta$", "Memory", r"$\Delta$"], body, [1])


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
    table("localisation", "lrrrrr", ["Frames evaluated", "$n$", "Confident (\\%)", "Hit (\\%)",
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


SECTIONS = (cover_curve, memory_usage, loss_ratio, training_runs, headline, a1_memory, a8_seeds, a4_lambda, a9_decomposition, a5_policy, a7_distance, a10_epochs,
            e1_local, e2_smoothing, e4_robustness, e12_ensemble, e9_fp16, online_price, operating, speed,
            minmax, alerts_per_video, memory_stats, calibration, datasets, localisation)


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
