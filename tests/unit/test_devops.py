"""DevOps: data ingestion, the DVC pipeline, the registries and the build orchestration."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import tarfile
from pathlib import Path

import cv2
import jsonschema
import numpy as np
import pytest
import yaml

from scripts import build_all, ingest, make_pipeline

ROOT = Path(__file__).resolve().parents[2]


def load_yaml(path: str) -> dict:
    return yaml.safe_load((ROOT / path).read_text(encoding="utf-8"))


# Registries --------------------------------------------------------------------------------------
@pytest.mark.parametrize("registry, schema", [("data/registry.yaml", "data/registry.schema.json"),
                                              ("models/registry.yaml", "models/registry.schema.json")])
def test_registries_follow_their_schemas(registry, schema):
    jsonschema.validate(load_yaml(registry), json.loads((ROOT / schema).read_text(encoding="utf-8")))


def test_model_versions_are_unique_and_production_models_carry_a_calibration():
    models = load_yaml("models/registry.yaml")["models"]
    keys = [(m["name"], m["version"]) for m in models]
    assert len(keys) == len(set(keys))
    production = [m for m in models if m["stage"] == "production"]
    assert {m["dataset"] for m in production} == {"ped2", "avenue"}
    for model in production:
        assert "calibration" in model and model["memory"] and model["variant"] == "pred"


def test_model_version_encodes_epochs_and_seed():
    for model in load_yaml("models/registry.yaml")["models"]:
        major, minor, _ = map(int, model["version"].split("."))
        assert major == model["training"]["epochs"]
        assert minor == model["training"]["seed"] - 2020


def test_registered_data_hash_is_the_manifest_hash():
    data = load_yaml("data/registry.yaml")["datasets"]
    for name, entry in data.items():
        manifest = json.loads((ROOT / entry["sha256_manifest"]).read_text(encoding="utf-8"))
        assert manifest["content_sha256"] == entry["content_sha256"]
        assert manifest["version"] == entry["version"]
    for model in load_yaml("models/registry.yaml")["models"]:
        assert model["data"]["content_sha256"] == data[model["dataset"]]["content_sha256"]


# Sources and ingestion ---------------------------------------------------------------------------
def test_every_source_is_pinned_by_size_and_sha256():
    for name, spec in load_yaml("data/sources.yaml")["datasets"].items():
        for entry in spec["archives"] + spec["labels"]:
            assert entry["url"].startswith("http")
            assert int(entry["bytes"]) > 0
            assert len(entry["sha256"]) == 64 and int(entry["sha256"], 16) >= 0
        assert set(spec["expected"]) == {"training_videos", "testing_videos", "testing_frames"}


def test_a_file_with_the_wrong_checksum_is_refused(tmp_path):
    path = tmp_path / "archive.zip"
    path.write_bytes(b"not the pinned bytes")
    entry = {"file": str(path), "url": "http://unused", "bytes": path.stat().st_size, "sha256": "0" * 64}
    with pytest.raises(ValueError, match="SHA-256"):
        ingest.fetch_and_verify(entry, check_only=True)
    entry["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    ingest.fetch_and_verify(entry, check_only=True)                 # the right bytes pass
    entry["bytes"] += 1
    with pytest.raises(ValueError, match="bytes"):
        ingest.fetch_and_verify(entry, check_only=True)


def test_check_mode_never_downloads(tmp_path):
    entry = {"file": str(tmp_path / "missing.zip"), "url": "http://unused", "bytes": 1, "sha256": "0" * 64}
    with pytest.raises(FileNotFoundError):
        ingest.fetch_and_verify(entry, check_only=True)


def tar_with(members: dict[str, bytes], path: Path) -> None:
    with tarfile.open(path, "w:gz") as bundle:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            bundle.addfile(info, io.BytesIO(data))


def test_an_archive_that_escapes_its_folder_is_refused(tmp_path):
    archive = tmp_path / "evil.tar.gz"
    tar_with({"../outside.txt": b"x"}, archive)
    with pytest.raises(ValueError, match="unsafe path"):
        ingest.extract(archive, tmp_path / "raw")
    assert not (tmp_path / "outside.txt").exists()


def test_ped2_style_archive_is_extracted_converted_and_validated(tmp_path, monkeypatch):
    """End to end on a miniature Ped2: 2 training and 2 test videos of 3 TIFF frames each."""
    _, frame = cv2.imencode(".tif", np.full((24, 36), 128, dtype=np.uint8))
    members = {}
    for split, count in (("Train", 2), ("Test", 2)):
        for video in range(1, count + 1):
            for index in range(1, 4):
                members[f"UCSD/UCSDped2/{split}/{split}{video:03d}/{index:03d}.tif"] = frame.tobytes()
    members["UCSD/UCSDped2/Test/Test001_gt/001.bmp"] = b"ignored"      # ground-truth folders are skipped
    # same layout as the real archive: UCSD_Anomaly_Dataset.v1p2/UCSDped2/Train/Train001/001.tif
    archive = tmp_path / "ped2.tar.gz"
    tar_with(members, archive)
    raw, output = tmp_path / "raw", tmp_path / "ped2"
    ingest.extract(archive, raw)
    ingest.extract(archive, raw)                                     # second call is a no-op
    ingest.convert("ped2", raw, output)
    labels = tmp_path / "labels.npy"
    np.save(labels, np.zeros(6, dtype=np.uint8))
    expected = {"training_videos": 2, "testing_videos": 2, "testing_frames": 6}
    assert ingest.valid(output, expected, labels) == []
    assert ingest.valid(output, {**expected, "testing_frames": 7}, labels)
    first, files = ingest.tree_hash(output)
    second, _ = ingest.tree_hash(output)
    assert first == second and files == 12


# Pipeline ----------------------------------------------------------------------------------------
def test_dvc_yaml_is_generated_from_the_run_list():
    runs = load_yaml("pipeline/runs.yaml")["runs"]
    assert load_yaml("dvc.yaml")["stages"] == make_pipeline.stages(runs)


def test_every_run_has_its_configuration_and_a_valid_name():
    runs = load_yaml("pipeline/runs.yaml")["runs"]
    for name, run in runs.items():
        assert make_pipeline_name_ok(name), name
        assert (ROOT / run["config"]).is_file()
        assert run["evaluate"].endswith(".pt")
        assert int(run["epochs"]) in {int(e) for e in run["keep"].split(",")}


def make_pipeline_name_ok(name: str) -> bool:
    from scripts.register_models import RUN
    return bool(RUN.match(name))


def test_every_build_step_calls_an_existing_module_and_writes_under_results():
    for step in build_all.STEPS:
        if step.command[1] == "-m":
            assert importlib.util.find_spec(step.command[2]) is not None, step.command[2]
        if step.skip_if:
            assert step.skip_if.startswith("results/")
            assert step.gpu, f"{step.name}: only expensive steps may be skipped"
