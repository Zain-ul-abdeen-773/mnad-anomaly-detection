"""Model versioning: register every trained run, and release the deployed ones.

    python -m scripts.register_models                       # (re)write models/registry.yaml
    python -m scripts.register_models --release mnad-ped2-pred-mem@20.0.0
    python -m scripts.register_models --verify               # checksums still match the files

Every run in ``pipeline/runs.yaml`` with a ``metrics.json`` becomes one model
version. A *model* is a configuration family (dataset, variant, memory and any
ablation tag); its *version* is ``<epochs>.<seed - 2020>.0``, so
``mnad-ped2-pred-mem@20.0.0`` is the 20-epoch, seed-2020 Ped2 prediction model
with memory. Each version records the SHA-256 of its checkpoint and
configuration, the data version and content hash it was trained on (from
``data/manifests/``), its test metrics and the git commit that registered it.

Stages: ``production`` (served by the API and the streaming demo), ``candidate``
(trained, waiting for a decision) and ``archived`` (an experiment, kept for the
record). ``--release`` publishes a version as a GitHub Release
``model-<name>-v<version>`` carrying the checkpoint, its calibration, the ONNX
export when there is one, the metrics and a model card; the API downloads its
model from there and checks the SHA-256 before loading it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import yaml

RUNS = Path("pipeline/runs.yaml")
REGISTRY = Path("models/registry.yaml")
MANIFESTS = Path("data/manifests")
RUN = re.compile(r"^(ped2|avenue)_(pred|recon)_(mem|nomem)(?:_(m\d+|lam\d+|tau\d+|aug|lr2e4))?(?:_e(\d+))?_s(\d{4})$")
PRODUCTION = {
    "ped2_pred_mem_e20_s2020": {"calibration": "results/calibration_ped2_e20.json",
                                "onnx": "results/onnx/ped2_pred_mem_e20.onnx"},
    "avenue_pred_mem_e2_s2020": {"calibration": "results/calibration_avenue_e2.json",
                                 "onnx": "results/onnx/avenue_pred_mem_e2.onnx"},
}
CANDIDATES = {"ped2_pred_mem_e60_s2020", "ped2_pred_nomem_e60_s2020"}
REPOSITORY = "Zain-ul-abdeen-773/mnad-anomaly-detection"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def git_commit() -> str:
    result = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    return result.stdout.strip() or "unknown"


def identity(run: str) -> tuple[str, str]:
    dataset, variant, memory, tag, epochs, seed = RUN.match(run).groups()
    info = json.loads((Path("results") / run / "run_info.json").read_text(encoding="utf-8"))
    name = f"mnad-{dataset}-{variant}-{memory}" + (f"-{tag}" if tag else "")
    return name, f"{int(info['epochs_done'])}.{int(seed) - 2020}.0"


def file_entry(path: Path) -> dict[str, Any]:
    return {"path": path.as_posix(), "bytes": path.stat().st_size, "sha256": sha256(path)}


def version_entry(run: str, spec: dict[str, Any], commit: str) -> dict[str, Any] | None:
    metrics_path = Path("results") / run / "metrics.json"
    checkpoint = Path("checkpoints") / run / spec["evaluate"]
    if not metrics_path.is_file() or not checkpoint.is_file():
        return None
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    manifest = json.loads((MANIFESTS / f"{spec['dataset']}.json").read_text(encoding="utf-8"))
    name, version = identity(run)
    stage = "production" if run in PRODUCTION else "candidate" if run in CANDIDATES else "archived"
    entry: dict[str, Any] = {
        "name": name, "version": version, "stage": stage, "run": run,
        "dataset": spec["dataset"], "variant": metrics["variant"], "memory": bool(metrics["use_memory"]),
        "training": {"config": file_entry(Path(spec["config"])), "epochs": spec["epochs"],
                     "seed": int(metrics["seed"])},
        "data": {"version": manifest["version"], "content_sha256": manifest["content_sha256"]},
        "checkpoint": file_entry(checkpoint),
        "metrics": {key: metrics[key] for key in ("auc", "auc_psnr_only", "auc_dist_only", "macro_auc",
                                                  "scored_frames")},
        "registered": {"commit": commit, "at": time.strftime("%Y-%m-%d")},
    }
    for key, path in PRODUCTION.get(run, {}).items():
        if Path(path).is_file():
            entry[key] = file_entry(Path(path))
    return entry


def build_registry(previous: dict[str, Any]) -> dict[str, Any]:
    runs = yaml.safe_load(RUNS.read_text(encoding="utf-8"))["runs"]
    commit = git_commit()
    old = {(m["name"], m["version"]): m for m in previous.get("models", [])}
    models = []
    for run, spec in runs.items():
        entry = version_entry(run, spec, commit)
        if entry is None:
            continue
        before = old.get((entry["name"], entry["version"]))
        if before and before["checkpoint"]["sha256"] == entry["checkpoint"]["sha256"]:
            entry["registered"] = before["registered"]          # unchanged file: keep its history
            if "release" in before:
                entry["release"] = before["release"]
        elif before:
            raise SystemExit(f"{entry['name']}@{entry['version']} changed on disk; bump the version instead")
        models.append(entry)
    return {
        "schema_version": 2,
        "store": {"artefacts": f"GitHub Releases of {REPOSITORY} (tag model-<name>-v<version>)",
                  "lineage": "dvc.lock pins the data, checkpoint and metrics of every stage"},
        "stages": {"production": "served by the API and the streaming demo",
                   "candidate": "trained and evaluated, waiting for a decision",
                   "archived": "an experiment of the report, kept for the record"},
        "models": models,
    }


def model_card(entry: dict[str, Any]) -> str:
    m = entry["metrics"]
    dist = f"{100 * m['auc_dist_only']:.2f}" if m["auc_dist_only"] is not None else "n/a"
    return f"""# {entry['name']} v{entry['version']}

MNAD (Park et al., CVPR 2020) re-implementation, {entry['variant']} variant,
{'with' if entry['memory'] else 'without'} the memory module, trained on {entry['dataset']} for
{entry['training']['epochs']} epochs with seed {entry['training']['seed']}.

| Frame AUC | PSNR only | Distance only | Macro AUC | Test frames |
|---|---|---|---|---|
| {100 * m['auc']:.2f} | {100 * m['auc_psnr_only']:.2f} | {dist} | {100 * m['macro_auc']:.2f} | {m['scored_frames']} |

* Data: {entry['dataset']} v{entry['data']['version']}, content SHA-256 `{entry['data']['content_sha256']}`.
* Checkpoint SHA-256: `{entry['checkpoint']['sha256']}`.
* Configuration: `{entry['training']['config']['path']}` (SHA-256 `{entry['training']['config']['sha256']}`).
* Registered from commit `{entry['registered']['commit']}`.

Intended use: research and teaching on the benchmark scene it was trained on. It is a
one-scene model: it does not transfer to another camera without retraining and
recalibration, and its alerts are not a safety system.
"""


def release(registry: dict[str, Any], target: str) -> None:
    name, _, version = target.partition("@")
    entry = next((m for m in registry["models"] if m["name"] == name and m["version"] == version), None)
    if entry is None:
        raise SystemExit(f"{target} is not registered")
    tag = f"model-{name}-v{version}"
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        assets = [shutil.copy(entry["checkpoint"]["path"], folder / "model.pt")]
        for key in ("calibration", "onnx"):
            if key in entry:
                assets.append(shutil.copy(entry[key]["path"], folder / Path(entry[key]["path"]).name))
        (folder / "metrics.json").write_text(json.dumps(entry, indent=2) + "\n", encoding="utf-8")
        (folder / "MODEL_CARD.md").write_text(model_card(entry), encoding="utf-8")
        assets += [folder / "metrics.json", folder / "MODEL_CARD.md"]
        command = ["gh", "release", "create", tag, *map(str, assets), "--repo", REPOSITORY,
                   "--title", f"Model {name} v{version}", "--notes-file", str(folder / "MODEL_CARD.md"),
                   "--latest=false"]
        subprocess.run(command, check=True)
    entry["release"] = {"tag": tag, "url": f"https://github.com/{REPOSITORY}/releases/tag/{tag}",
                        "model_url": f"https://github.com/{REPOSITORY}/releases/download/{tag}/model.pt"}


def verify(registry: dict[str, Any]) -> int:
    failures = 0
    for entry in registry["models"]:
        for key in ("checkpoint", "calibration", "onnx"):
            item = entry.get(key) if key != "checkpoint" else entry["checkpoint"]
            if item and Path(item["path"]).is_file() and sha256(Path(item["path"])) != item["sha256"]:
                print(f"MISMATCH {entry['name']}@{entry['version']} {key}: {item['path']}")
                failures += 1
    print(f"verified {len(registry['models'])} model versions, {failures} mismatches")
    return failures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--release", metavar="NAME@VERSION")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    previous = yaml.safe_load(REGISTRY.read_text(encoding="utf-8")) if REGISTRY.is_file() else {}
    if args.verify:
        raise SystemExit(1 if verify(previous) else 0)
    registry = build_registry(previous if previous.get("schema_version") == 2 else {})
    if args.release:
        release(registry, args.release)
    REGISTRY.write_text("# Written by scripts/register_models.py. Do not edit by hand.\n"
                        + yaml.safe_dump(registry, sort_keys=False, width=120), encoding="utf-8")
    counts = {s: sum(m["stage"] == s for m in registry["models"]) for s in registry["stages"]}
    print(f"registered {len(registry['models'])} model versions: {counts}")


if __name__ == "__main__":
    main()
