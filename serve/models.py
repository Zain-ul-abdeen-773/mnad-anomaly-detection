"""The models the API serves: the production entries of models/registry.yaml.

Each production model is resolved to a checkpoint and a calibration file whose SHA-256 matches
the registry. A file already in the working tree is used as it is; otherwise the asset is
downloaded from the model's GitHub Release into the cache and checked before use. A file that
does not match is never served.

    python -m serve.models --fetch      # download and verify (the Docker build runs this)
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import yaml

REGISTRY = Path(os.environ.get("MNAD_REGISTRY", "models/registry.yaml"))
CACHE = Path(os.environ.get("MNAD_MODEL_CACHE", "model_cache"))
REPOSITORY = "Zain-ul-abdeen-773/mnad-anomaly-detection"


@dataclass(frozen=True)
class ServedModel:
    name: str
    version: str
    dataset: str
    checkpoint: Path
    calibration: Path
    metrics: dict[str, Any]
    release: str | None

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "version": self.version, "dataset": self.dataset,
                "frame_auc": round(100 * self.metrics["auc"], 2),
                "macro_auc": round(100 * self.metrics["macro_auc"], 2),
                "test_frames": self.metrics["scored_frames"], "release": self.release}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def production(registry: dict[str, Any]) -> list[dict[str, Any]]:
    return [m for m in registry["models"] if m["stage"] == "production"]


def release_tag(entry: dict[str, Any]) -> str:
    return entry.get("release", {}).get("tag") or f"model-{entry['name']}-v{entry['version']}"


def asset_url(entry: dict[str, Any], filename: str) -> str:
    return f"https://github.com/{REPOSITORY}/releases/download/{release_tag(entry)}/{filename}"


def http_download(url: str, destination: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "mnad-serve"})
    with urllib.request.urlopen(request, timeout=120) as response, destination.open("wb") as handle:
        shutil.copyfileobj(response, handle, 1 << 22)
        expected = response.headers.get("Content-Length")
    if expected is not None and destination.stat().st_size != int(expected):
        raise OSError(f"{url}: received {destination.stat().st_size} of {expected} bytes")


def materialise(entry: dict[str, Any], key: str, asset: str, cache: Path,
                download: Callable[[str, Path], None] | None) -> Path:
    """A local file with the registered SHA-256 for entry[key], downloading it if allowed."""
    item = entry[key]
    candidates = [Path(item["path"]), cache / entry["name"] / entry["version"] / asset]
    for path in candidates:
        if path.is_file() and sha256(path) == item["sha256"]:
            return path
    if download is None:
        raise FileNotFoundError(f"{entry['name']}@{entry['version']}: no verified {key} and downloads are off")
    target = candidates[1]
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    digest, attempts = "", 3
    for attempt in range(1, attempts + 1):                # a dropped connection is worth a retry
        try:
            download(asset_url(entry, asset), partial)
            digest = sha256(partial)
        except OSError as error:
            digest = f"failed ({error})"
        if digest == item["sha256"]:
            partial.replace(target)
            return target
        partial.unlink(missing_ok=True)
        print(f"  {entry['name']}@{entry['version']} {key}: attempt {attempt}/{attempts}: {digest[:80]}")
    raise ValueError(f"{entry['name']}@{entry['version']} {key}: downloaded SHA-256 {digest} "
                     f"does not match the registry ({item['sha256']})")


def resolve(registry: dict[str, Any] | None = None, cache: Path = CACHE,
            download: Callable[[str, Path], None] | None = http_download) -> dict[str, ServedModel]:
    registry = registry if registry is not None else yaml.safe_load(REGISTRY.read_text(encoding="utf-8"))
    served = {}
    for entry in production(registry):
        checkpoint = materialise(entry, "checkpoint", "model.pt", cache, download)
        calibration = materialise(entry, "calibration", Path(entry["calibration"]["path"]).name, cache, download)
        served[entry["name"]] = ServedModel(entry["name"], entry["version"], entry["dataset"], checkpoint,
                                            calibration, entry["metrics"], entry.get("release", {}).get("url"))
    return served


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fetch", action="store_true", help="download missing assets (default: local only)")
    args = parser.parse_args()
    for name, model in resolve(download=http_download if args.fetch else None).items():
        print(f"{name}@{model.version}: {model.checkpoint} + {model.calibration} (verified)")


if __name__ == "__main__":
    main()
