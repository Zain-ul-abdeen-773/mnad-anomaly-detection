"""Collect the retraining ablations into the brief's Section 9.1 CSV format.

    A2  memory size M           A3  memory loss weights       A6  read temperature
    recon_lr  reconstruction at 2e-4 against the paper's 2e-5 (brief Section 7.1)
    E13 robust training: the augmented model against the baseline on the E4 grid

Every row is read from ``results/<run>/metrics.json`` (and ``E4.csv`` for E13);
a run that has not finished is left out, so the script can run at any time.

    python -m scripts.collect_retraining_ablations
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

RESULTS = Path("results")
ABL = RESULTS / "ablations"
FIELDS = ["setting", "value", "seed", "auc", "auc_psnr_only", "auc_dist_only", "macro_auc", "epochs", "run_name"]
BASE = "ped2_pred_mem_e2_s2020"
SWEEPS: dict[str, list[tuple[str, float, str]]] = {
    "A2": [("M_5", 5, "ped2_pred_mem_m5_s2020"), ("M_10 (paper)", 10, BASE),
           ("M_20", 20, "ped2_pred_mem_m20_s2020"), ("M_50", 50, "ped2_pred_mem_m50_s2020")],
    "A3": [("lambda_0", 0.0, "ped2_pred_mem_lam0_s2020"), ("lambda_0.01", 0.01, "ped2_pred_mem_lam001_s2020"),
           ("lambda_0.1 (paper)", 0.1, BASE), ("lambda_1", 1.0, "ped2_pred_mem_lam1_s2020")],
    "A6": [("tau_0.1", 0.1, "ped2_pred_mem_tau01_s2020"), ("tau_0.5", 0.5, "ped2_pred_mem_tau05_s2020"),
           ("tau_1 (paper)", 1.0, BASE)],
    "recon_lr": [("memory lr 2e-5 (paper)", 2e-5, "ped2_recon_mem_e2_s2020"),
                 ("memory lr 2e-4 (deviation)", 2e-4, "ped2_recon_mem_lr2e4_s2020"),
                 ("no memory lr 2e-5 (paper)", 2e-5, "ped2_recon_nomem_e2_s2020"),
                 ("no memory lr 2e-4 (deviation)", 2e-4, "ped2_recon_nomem_lr2e4_s2020")],
}
E13_RUNS = {"baseline (no augmentation)": "ped2_pred_mem_e2_s2020",
            "augmented training": "ped2_pred_mem_aug_s2020",
            "no memory": "ped2_pred_nomem_e2_s2020"}


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def row_for(setting: str, value: float, run: str) -> dict[str, Any] | None:
    path = RESULTS / run / "metrics.json"
    if not path.is_file():
        return None
    metrics = json.loads(path.read_text(encoding="utf-8"))
    info = json.loads((RESULTS / run / "run_info.json").read_text(encoding="utf-8"))
    return {"setting": setting, "value": value, "seed": metrics["seed"], "auc": metrics["auc"],
            "auc_psnr_only": metrics["auc_psnr_only"], "auc_dist_only": metrics.get("auc_dist_only") or "",
            "macro_auc": metrics["macro_auc"], "epochs": info["epochs_done"], "run_name": run}


def e13() -> list[dict[str, Any]]:
    """For every E4 condition: the AUC of each model, and the drop from its own clean AUC."""
    if not (ABL / "E4.csv").is_file():
        return []
    grid = list(csv.DictReader((ABL / "E4.csv").open(encoding="utf-8")))
    by = {(r["condition"], r["level"], r["run"]): float(r["auc"]) for r in grid}
    conditions = sorted({(r["condition"], r["level"]) for r in grid if r["condition"] != "clean"},
                        key=lambda c: (c[0], float(c[1])))
    rows = []
    for condition, level in [("clean", "0")] + conditions:
        row: dict[str, Any] = {"condition": condition, "level": level}
        for label, run in E13_RUNS.items():
            clean = next((v for (c, _, r), v in by.items() if c == "clean" and r == run), None)
            auc = by.get((condition, level, run), clean if condition == "clean" else None)
            row[f"auc {label}"] = "" if auc is None else auc
            row[f"drop {label}"] = "" if auc is None or clean is None else clean - auc
        rows.append(row)
    return rows


def main() -> None:
    ABL.mkdir(parents=True, exist_ok=True)
    for name, spec in SWEEPS.items():
        rows = [r for r in (row_for(*s) for s in spec) if r]
        write_csv(ABL / f"{name}.csv", rows, FIELDS)
        print(f"{name}: {len(rows)}/{len(spec)} settings")
        for r in rows:
            print(f"   {r['setting']:<30} {100 * r['auc']:.2f}")
    rows = e13()
    if rows:
        write_csv(ABL / "E13.csv", rows, list(rows[0]))
        print(f"E13: {len(rows)} conditions")


if __name__ == "__main__":
    main()
