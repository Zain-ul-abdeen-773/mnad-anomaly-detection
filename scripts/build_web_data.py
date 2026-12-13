"""Export everything the web front end (web/) shows, from results/, the registries and the report.

    python -m scripts.build_web_data

Writes ``web/public/data/web.json`` (every number and series the charts draw),
``web/public/data/stream_<dataset>.json`` (per-frame PSNR, distance and labels for the in-browser
replay, the same payload as the legacy site), ``web/public/media/`` (the camera-feed GIFs and the
qualitative report figures) and ``web/public/samples/`` (short lossless clips for the live API).

Numbers that the report states come from its generated ``numbers.tex``, so the site, the PDF and
the console cannot disagree. Nothing here runs a model.
"""

from __future__ import annotations

import csv
import json
import shutil
import subprocess
from datetime import date
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from PIL import Image

from demo import console_data as data
from scripts.build_site import report_numbers, stream_payload
from scripts.make_report_assets import PAPER_AUC
from src.data.dataset import list_frames, list_videos

WEB = Path("web/public")
RESULTS = Path("results")
ABL = RESULTS / "ablations"
ANALYSIS = RESULTS / "analysis"
FIGURES = Path("report/figures")
MEDIA_FIGURES = ("memory_space", "localisation_maps", "failure_cases", "localisation_alerts",
                 "memory_attention", "score_decomposition", "pipeline_diagram")
# video, first frame, frames, fps. Ped2 only: a lossless Avenue clip of useful length is about 20 MB.
SAMPLES = {"ped2": ("04", 0, 150, 15.0)}
FIGURE_WIDTH = 1400


def rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def num(value: str | None, digits: int = 4) -> float | None:
    if value in (None, "", "nan"):
        return None
    return round(float(value), digits)


def pct(value: str | None) -> float | None:
    return None if value in (None, "", "nan") else round(100 * float(value), 2)


# ------------------------------------------------------------------ sections
def datasets() -> dict[str, Any]:
    out = {}
    for name, (fps, size) in {"ped2": (15.0, "360 × 240"), "avenue": (25.0, "640 × 360")}.items():
        stream = json.loads((WEB / "data" / f"stream_{name}.json").read_text(encoding="utf-8"))
        test = []
        for video, payload in stream["videos"].items():
            labels = np.asarray(payload["labels"])
            events = int(np.sum(np.diff(np.concatenate([[0], labels])) == 1))
            test.append({"video": video, "frames": int(labels.size),          # labels are per frame
                         "abnormal": int(labels.sum()), "events": events})
        root = Path("dataset") / name / "training" / "frames"
        train = [{"video": v, "frames": len(list_frames(root / v))} for v in list_videos(root)] if root.is_dir() else []
        manifest = json.loads((Path("data/manifests") / f"{name}.json").read_text(encoding="utf-8"))
        out[name] = {"label": data.DATASET_LABEL[name], "fps": fps, "resolution": size, "train": train,
                     "test": test, "version": manifest["version"], "content_sha256": manifest["content_sha256"],
                     "files": manifest["files"]}
    return out


def headline() -> list[dict[str, Any]]:
    summary = {r["run_name"]: r for r in rows(RESULTS / "summary.csv")}
    out = []
    for dataset, variant, epochs in (("ped2", "pred", 2), ("ped2", "pred", 20), ("ped2", "pred", 60), ("ped2", "recon", 2),
                                     ("avenue", "pred", 2), ("avenue", "recon", 2)):
        pair = [f"{dataset}_{variant}_{tag}_e{epochs}_s2020" for tag in ("nomem", "mem")]
        if not all(run in summary for run in pair):
            continue  # the 60-epoch pair is optional
        for memory in (False, True):
            run = pair[memory]
            r = summary[run]
            out.append({"run": run, "dataset": dataset, "variant": variant, "epochs": epochs, "memory": memory,
                        "auc": pct(r["auc"]), "psnr_only": pct(r["auc_psnr_only"]), "dist_only": pct(r["auc_dist_only"]),
                        "macro": pct(r["macro_auc"]), "paper": PAPER_AUC[(dataset, variant, memory)]})
    return out


def seeds() -> list[dict[str, Any]]:
    return [{"seed": int(r["seed"]), "memory": r["memory"] == "True", "auc": pct(r["frame_auc"])}
            for r in rows(ABL / "A8.csv") if r["seed"].isdigit()]


def bootstrap() -> dict[str, Any]:
    return {"auc": [{"run": r["run_name"], "dataset": r["dataset"], "auc": pct(r["auc"]), "low": pct(r["ci_low"]),
                     "high": pct(r["ci_high"])} for r in rows(ANALYSIS / "bootstrap_auc.csv")],
            "gain": [{"run": r["memory_run"], "gain": pct(r["gain"]), "low": pct(r["ci_low"]), "high": pct(r["ci_high"]),
                      "share": num(r["share_of_resamples_memory_better"], 3)} for r in rows(ANALYSIS / "bootstrap_gain.csv")]}


def training() -> dict[str, Any]:
    out = {}
    for run in ("ped2_pred_mem_e20_s2020", "ped2_pred_nomem_e20_s2020"):
        log = rows(RESULTS / run / "train_log.csv")
        epochs: dict[int, list[dict]] = {}
        for r in log:
            if not r["loss"] or not r["reconstruction"]:
                continue
            epochs.setdefault(int(r["epoch"]), []).append(r)
        # Mean of the logged steps of each epoch (the iteration counter restarts every epoch).
        out[run] = [{"epoch": e, "loss": num(sum(float(r["loss"]) for r in rs) / len(rs), 6),
                     "reconstruction": num(sum(float(r["reconstruction"]) for r in rs) / len(rs), 6)}
                    for e, rs in sorted(epochs.items())]
    a10 = {}
    for folder in sorted((ABL / "A10").glob("*")):
        curve = rows(folder / "auc_vs_epoch.csv")
        if curve:
            a10[folder.name] = [{"epoch": int(r["epoch"]), "auc": pct(r["auc"])} for r in curve]
    return {"loss": out, "auc_vs_epoch": a10}


def retraining() -> dict[str, Any]:
    out = {}
    for tag in ("A2", "A3", "A6"):
        out[tag] = [{"setting": r["setting"], "value": r["value"], "auc": pct(r["auc"]), "psnr_only": pct(r["auc_psnr_only"]),
                     "dist_only": pct(r["auc_dist_only"]), "run": r["run_name"]} for r in rows(ABL / f"{tag}.csv")]
    out["usage"] = [{"setting": r["setting"], "items": int(r["items"]), "used": int(r["items_used_over_1pct"]),
                     "busiest": pct(r["max_item_share"]), "cosine": num(r["mean_offdiag_cosine"], 3)}
                    for r in rows(ANALYSIS / "memory_ablation_usage.csv")]
    out["recon_lr"] = [{"setting": r["setting"], "value": r["value"], "auc": pct(r["auc"]), "run": r["run_name"]}
                       for r in rows(ABL / "recon_lr.csv")]
    return out


def robustness() -> list[dict[str, Any]]:
    return [{"condition": r["condition"], "level": r["level"], "run": r["run"], "auc": pct(r["auc"]),
             "psnr_only": pct(r["auc_psnr_only"])} for r in rows(ABL / "E4.csv")]


def streaming() -> dict[str, Any]:
    operating = [{"dataset": r["dataset"], "percentile": num(r["threshold_percentile"], 2),
                  "threshold": float(r["threshold"]),
                  "persistence": num(r["persistence_seconds"], 2), "alerts": int(r["alerts"]),
                  "false_alarms": int(r["false_alarms"]), "recall": pct(r["event_recall"]),
                  "events": int(r["events"]), "detected": int(r["events_detected"])}
                 for r in rows(ANALYSIS / "operating_curve.csv")]
    latency = [{"dataset": r["dataset"], "video": r["video"], "seconds": num(r["event_seconds"], 2),
                "detected": r["detected"] == "True", "latency": num(r["latency_seconds"], 2)}
               for r in rows(ANALYSIS / "event_latency.csv")]
    speed = [{"setting": r["setting"], "ms": num(r["ms_per_frame"], 2), "fps": num(r["fps"], 1),
              "device": r["device_name"]} for r in rows(ANALYSIS / "speed_table.csv")]
    return {"operating": operating, "latency": latency, "speed": speed}


def registry() -> dict[str, Any]:
    models = yaml.safe_load(Path("models/registry.yaml").read_text(encoding="utf-8"))["models"]
    data_registry = yaml.safe_load(Path("data/registry.yaml").read_text(encoding="utf-8"))["datasets"]
    return {
        "models": [{"name": m["name"], "version": m["version"], "stage": m["stage"], "dataset": m["dataset"],
                    "auc": pct(m["metrics"]["auc"]), "epochs": m["training"]["epochs"],
                    "sha256": m["checkpoint"]["sha256"], "release": m.get("release", {}).get("url"),
                    "data_sha256": m["data"]["content_sha256"]} for m in models],
        "data": [{"name": k, "version": v["version"], "content_sha256": v["content_sha256"],
                  "status": v["status"]} for k, v in data_registry.items()],
        "stages": len(yaml.safe_load(Path("dvc.yaml").read_text(encoding="utf-8"))["stages"]),
        "runs": len(yaml.safe_load(Path("pipeline/runs.yaml").read_text(encoding="utf-8"))["runs"]),
        "workflows": sorted(p.stem for p in Path(".github/workflows").glob("*.yml")),
    }


# ------------------------------------------------------------------ media
def copy_media() -> list[str]:
    media = WEB / "media"
    media.mkdir(parents=True, exist_ok=True)
    copied = []
    for name in ("fallback_ped2", "fallback_avenue"):
        source = Path("demo") / f"{name}.gif"
        if source.is_file():
            shutil.copy2(source, media / f"feed_{name.split('_')[1]}.gif")
            copied.append(f"feed_{name.split('_')[1]}.gif")
    for name in MEDIA_FIGURES:
        source = FIGURES / f"{name}.png"
        if not source.is_file():
            continue
        with Image.open(source) as image:
            if image.width > FIGURE_WIDTH:
                image = image.resize((FIGURE_WIDTH, round(image.height * FIGURE_WIDTH / image.width)), Image.LANCZOS)
            image.save(media / source.name, optimize=True)
        copied.append(source.name)
    return copied


def write_samples() -> list[dict[str, Any]]:
    """Short FFV1 (lossless) clips from the test sets: the API scores exactly the benchmark pixels."""
    out = WEB / "samples"
    out.mkdir(parents=True, exist_ok=True)
    samples = []
    for dataset, (video, first, count, fps) in SAMPLES.items():
        frames = list_frames(Path("dataset") / dataset / "testing" / "frames" / video)[first:first + count]
        if not frames:
            continue
        path = out / f"{dataset}_test{video}.avi"
        if not path.is_file():
            image = cv2.imread(str(frames[0]))
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), fps, (image.shape[1], image.shape[0]))
            for frame in frames:
                writer.write(cv2.imread(str(frame)))
            writer.release()
        samples.append({"file": f"samples/{path.name}", "dataset": dataset, "video": video, "first_frame": first,
                        "frames": len(frames), "fps": fps, "bytes": path.stat().st_size,
                        "model": f"mnad-{dataset}-pred-mem"})
    return samples


def commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main() -> None:
    (WEB / "data").mkdir(parents=True, exist_ok=True)
    for dataset in ("ped2", "avenue"):
        payload = stream_payload(dataset)
        (WEB / "data" / f"stream_{dataset}.json").write_text(json.dumps(payload, separators=(",", ":")),
                                                             encoding="utf-8")
    payload = {
        "generated": date.today().isoformat(), "commit": commit(), "numbers": report_numbers(),
        "datasets": datasets(), "headline": headline(), "seeds": seeds(), "bootstrap": bootstrap(),
        "training": training(), "retraining": retraining(), "robustness": robustness(),
        "streaming": streaming(), "registry": registry(), "not_run": [list(i) for i in data.NOT_RUN],
        "media": copy_media(), "samples": write_samples(),
    }
    (WEB / "data" / "web.json").write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    size = (WEB / "data" / "web.json").stat().st_size // 1024
    print(f"web data written to {WEB}/ (web.json {size} KB, {len(payload['media'])} media, "
          f"{len(payload['samples'])} samples)")


if __name__ == "__main__":
    main()
