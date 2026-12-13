"""Automated data ingestion: fetch, verify, extract, convert, validate, version.

    python -m scripts.ingest --dataset all            # everything, idempotent
    python -m scripts.ingest --dataset ped2 --check   # verify only, change nothing
    python -m scripts.ingest --probe                  # are the sources still there and unchanged?

For each dataset in ``data/sources.yaml``:

1. fetch     download any archive or label file that is missing (resumable);
2. verify    refuse any file whose size or SHA-256 differs from the pinned value;
3. extract   unpack the archive into ``dataset/raw/<dataset>/`` (once);
4. convert   write the frame layout ``dataset/<dataset>/{training,testing}/frames/<video>/``
             with the existing ``prepare_ped2`` / ``prepare_avenue`` code;
5. validate  video and frame counts must equal the pinned expectations, and the
             label array must have one entry per test frame;
6. version   write ``data/manifests/<dataset>.json``: per-video frame counts and a
             content hash of every frame, and mark the dataset registered in
             ``data/registry.yaml``. DVC (``dvc.yaml``) versions the frames themselves.

A step whose output already exists and validates is skipped, so the script is
safe to run on every pipeline run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from src.data.dataset import list_frames, list_videos

SOURCES = Path("data/sources.yaml")
REGISTRY = Path("data/registry.yaml")
MANIFESTS = Path("data/manifests")
RAW = Path("dataset/raw")
CHUNK = 1 << 22


# ------------------------------------------------------------------ fetch and verify
def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def download(url: str, destination: Path, expected_bytes: int) -> None:
    """Resumable download into ``<destination>.part``, renamed only when complete."""
    partial = destination.with_suffix(destination.suffix + ".part")
    destination.parent.mkdir(parents=True, exist_ok=True)
    start = partial.stat().st_size if partial.exists() else 0
    request = urllib.request.Request(url, headers={"User-Agent": "mnad-ingest/1.0"})
    if start:
        request.add_header("Range", f"bytes={start}-")
    with urllib.request.urlopen(request, timeout=60) as response, partial.open("ab" if start else "wb") as out:
        if start and response.status != 206:      # server ignored the range: start again
            out.seek(0)
            out.truncate()
            start = 0
        done, last = start, time.monotonic()
        while block := response.read(CHUNK):
            out.write(block)
            done += len(block)
            if time.monotonic() - last > 5:
                print(f"    {destination.name}: {done / 1e6:.0f} / {expected_bytes / 1e6:.0f} MB", flush=True)
                last = time.monotonic()
    partial.replace(destination)


def fetch_and_verify(entry: dict[str, Any], check_only: bool) -> None:
    path = Path(entry["file"])
    if not path.is_file():
        if check_only:
            raise FileNotFoundError(f"{path} is missing")
        print(f"  fetch   {path} <- {entry['url']}")
        download(entry["url"], path, int(entry["bytes"]))
    size = path.stat().st_size
    if size != int(entry["bytes"]):
        raise ValueError(f"{path}: {size} bytes, expected {entry['bytes']}")
    digest = sha256(path)
    if digest != entry["sha256"]:
        raise ValueError(f"{path}: SHA-256 {digest} does not match the pinned {entry['sha256']}")
    print(f"  verify  {path}  sha256 ok")


# ------------------------------------------------------------------ extract
def extract(archive: Path, destination: Path) -> None:
    marker = destination / f".extracted-{archive.name}"
    if marker.exists():
        print(f"  extract {archive.name}: already done")
        return
    destination.mkdir(parents=True, exist_ok=True)
    print(f"  extract {archive.name} -> {destination}")
    root = destination.resolve()
    if archive.name.endswith((".tar.gz", ".tgz", ".tar")):
        with tarfile.open(archive) as bundle:
            for member in bundle.getmembers():           # refuse paths that escape the folder
                if not (root / member.name).resolve().is_relative_to(root):
                    raise ValueError(f"unsafe path in {archive}: {member.name}")
            bundle.extractall(destination, filter="data")
    else:
        with zipfile.ZipFile(archive) as bundle:
            for name in bundle.namelist():
                if not (root / name).resolve().is_relative_to(root):
                    raise ValueError(f"unsafe path in {archive}: {name}")
            bundle.extractall(destination)
    marker.write_text(time.strftime("%Y-%m-%dT%H:%M:%S"), encoding="utf-8")


def find_dir(root: Path, name: str) -> Path:
    matches = sorted(p for p in root.rglob(name) if p.is_dir())
    if not matches:
        raise FileNotFoundError(f"no folder named {name} under {root}")
    return matches[0]


# ------------------------------------------------------------------ convert and validate
def counts(output: Path) -> dict[str, dict[str, int]]:
    result = {}
    for split in ("training", "testing"):
        split_dir = output / split / "frames"
        result[split] = {v: len(list_frames(split_dir / v)) for v in list_videos(split_dir)} if split_dir.is_dir() else {}
    return result


def valid(output: Path, expected: dict[str, int], labels: Path) -> list[str]:
    found = counts(output)
    problems = []
    if len(found["training"]) != expected["training_videos"]:
        problems.append(f"{len(found['training'])} training videos, expected {expected['training_videos']}")
    if len(found["testing"]) != expected["testing_videos"]:
        problems.append(f"{len(found['testing'])} testing videos, expected {expected['testing_videos']}")
    total = sum(found["testing"].values())
    if total != expected["testing_frames"]:
        problems.append(f"{total} testing frames, expected {expected['testing_frames']}")
    if labels.is_file():
        n = np.load(labels, allow_pickle=False).reshape(-1).size
        if n != expected["testing_frames"]:
            problems.append(f"{labels} has {n} labels for {expected['testing_frames']} test frames")
    if any(c == 0 for split in found.values() for c in split.values()):
        problems.append("an empty video folder")
    return problems


def convert(dataset: str, raw: Path, output: Path) -> None:
    if output.exists():
        shutil.rmtree(output)
    if dataset == "ped2":
        from scripts.prepare_ped2 import convert_split

        source = find_dir(raw, "UCSDped2")             # UCSDped2/Train/Train001/001.tif
        convert_split(source / "Train", output, "Train", "training")
        convert_split(source / "Test", output, "Test", "testing")
    else:
        from scripts.prepare_avenue import extract_split

        extract_split(find_dir(raw, "training_videos"), output, "training")
        extract_split(find_dir(raw, "testing_videos"), output, "testing")


# ------------------------------------------------------------------ version
def tree_hash(output: Path) -> tuple[str, int]:
    """SHA-256 over (relative path, file SHA-256) of every frame, in sorted order."""
    digest, files = hashlib.sha256(), 0
    for path in sorted(p for p in output.rglob("*") if p.is_file()):
        digest.update(path.relative_to(output).as_posix().encode())
        digest.update(sha256(path).encode())
        files += 1
    return digest.hexdigest(), files


def write_manifest(dataset: str, spec: dict[str, Any], output: Path) -> dict[str, Any]:
    content, files = tree_hash(output)
    labels = Path(spec["labels"][0]["file"])
    label_array = np.load(labels, allow_pickle=False).reshape(-1)
    manifest = {
        "dataset": dataset,
        "version": spec["version"],
        "frames_root": output.as_posix(),
        "content_sha256": content,
        "files": files,
        "videos": counts(output),
        "labels": {"file": labels.as_posix(), "sha256": spec["labels"][0]["sha256"],
                   "frames": int(label_array.size), "abnormal": int(label_array.sum())},
        "sources": [{"file": a["file"], "sha256": a["sha256"]} for a in spec["archives"]],
    }
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    (MANIFESTS / f"{dataset}.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def register(dataset: str, manifest: dict[str, Any]) -> None:
    registry = yaml.safe_load(REGISTRY.read_text(encoding="utf-8"))
    entry = registry["datasets"][dataset]
    entry.update({"status": "registered", "version": manifest["version"],
                  "sha256_manifest": f"data/manifests/{dataset}.json",
                  "content_sha256": manifest["content_sha256"], "dvc_pointer": f"dvc.lock (stage ingest_{dataset})"})
    entry["notes"] = ("Ingested by scripts/ingest.py from the pinned archives in data/sources.yaml; "
                      "frames versioned by DVC (dvc.yaml stage ingest). Never commit raw frames.")
    REGISTRY.write_text(yaml.safe_dump(registry, sort_keys=False, allow_unicode=True), encoding="utf-8")


# ------------------------------------------------------------------ driver
def ingest(dataset: str, spec: dict[str, Any], check_only: bool, force: bool) -> None:
    print(f"[{dataset}] version {spec['version']}")
    for entry in spec["archives"] + spec["labels"]:
        fetch_and_verify(entry, check_only)
    output = Path("dataset") / dataset
    labels = Path(spec["labels"][0]["file"])
    problems = valid(output, spec["expected"], labels)
    if check_only:
        if problems:
            raise ValueError(f"{dataset}: " + "; ".join(problems))
        print(f"  check   {dataset}: layout valid")
        return
    if problems or force:
        raw = RAW / dataset
        for archive in spec["archives"]:
            extract(Path(archive["file"]), raw)
        print(f"  convert {dataset} -> {output}" + (f"  (was: {'; '.join(problems)})" if problems else ""))
        convert(dataset, raw, output)
        problems = valid(output, spec["expected"], labels)
        if problems:
            raise ValueError(f"{dataset} after conversion: " + "; ".join(problems))
    else:
        print(f"  convert {dataset}: frames present and valid, skipped")
    manifest = write_manifest(dataset, spec, output)
    register(dataset, manifest)
    print(f"  version {dataset}: {manifest['files']} files, content {manifest['content_sha256'][:16]}")


# ------------------------------------------------------------------ probe
def probe_one(entry: dict[str, Any], full_below: int = 1 << 20, timeout: float = 30.0) -> tuple[str, str]:
    """('ok' | 'changed' | 'unreachable', detail) for one pinned source, without a big download.

    Small files are fetched and hashed; large ones are checked by their Content-Length.
    """
    request = urllib.request.Request(entry["url"], headers={"User-Agent": "mnad-ingest"},
                                     method="GET" if int(entry["bytes"]) < full_below else "HEAD")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            if request.method == "GET":
                body = response.read()
                digest = hashlib.sha256(body).hexdigest()
                if digest != entry["sha256"]:
                    return "changed", f"SHA-256 {digest[:16]}... != pinned {entry['sha256'][:16]}..."
                return "ok", f"{len(body)} bytes, SHA-256 matches"
            length = response.headers.get("Content-Length")
    except OSError as error:
        return "unreachable", f"{type(error).__name__}: {error}"
    if length is None:
        return "ok", "reachable (no Content-Length to compare)"
    if int(length) != int(entry["bytes"]):
        return "changed", f"{length} bytes != pinned {entry['bytes']}"
    return "ok", f"{length} bytes, size matches"


def probe(sources: dict[str, Any], names: list[str]) -> int:
    """Exit status 1 if any source changed; an unreachable source is only a warning."""
    changed = 0
    for name in names:
        for entry in sources[name]["archives"] + sources[name]["labels"]:
            status, detail = probe_one(entry)
            print(f"[{name}] {status:<11} {entry['url']}  {detail}")
            if status == "changed":
                changed += 1
                print(f"::error title=Data source changed::{entry['url']}: {detail}")
            elif status == "unreachable":
                print(f"::warning title=Data source unreachable::{entry['url']}: {detail}")
    return 1 if changed else 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="all", choices=("all", "ped2", "avenue"))
    parser.add_argument("--check", action="store_true", help="verify files and layout only")
    parser.add_argument("--force", action="store_true", help="re-extract and re-convert even if valid")
    parser.add_argument("--probe", action="store_true", help="check the remote sources, download nothing big")
    args = parser.parse_args()
    sources = yaml.safe_load(SOURCES.read_text(encoding="utf-8"))["datasets"]
    names = list(sources) if args.dataset == "all" else [args.dataset]
    if args.probe:
        raise SystemExit(probe(sources, names))
    try:
        for name in names:
            ingest(name, sources[name], args.check, args.force)
    except (OSError, ValueError) as error:
        print(f"ingest failed: {error}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
