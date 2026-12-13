"""Guards on the DevOps definitions: what runs where, and what the registries may claim."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"


def _read_yaml(path: Path):
    return yaml.load(path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)


def _triggers(workflow: dict) -> dict:
    return workflow.get("on", workflow.get(True, {}))


def test_every_workflow_declares_least_privilege_permissions():
    for path in WORKFLOWS.glob("*.yml"):
        workflow = _read_yaml(path)
        assert "permissions" in workflow, f"{path.name} inherits the default token permissions"
        assert workflow["permissions"] in ({"contents": "read"}, {"contents": "write"},
                                           {"contents": "read", "security-events": "write"},
                                           {"contents": "write", "pull-requests": "write"}), path.name


def test_training_only_runs_on_request_on_a_self_hosted_gpu_runner():
    workflow = _read_yaml(WORKFLOWS / "train.yml")
    assert set(_triggers(workflow)) == {"workflow_dispatch"}
    assert workflow["jobs"]["train"]["runs-on"] == ["self-hosted", "gpu"]
    for path in WORKFLOWS.glob("*.yml"):
        if path.name != "train.yml":
            assert "src.train" not in path.read_text(encoding="utf-8"), f"{path.name} trains on a hosted runner"


def test_pull_requests_never_publish_or_deploy():
    workflow = _read_yaml(WORKFLOWS / "api.yml")
    push = next(s for s in workflow["jobs"]["image"]["steps"] if s.get("name") == "Push to GitHub Container Registry")
    assert "pull_request" in push["if"] and "refs/heads/main" in push["if"]
    deploy = workflow["jobs"]["huggingface"]["if"]
    assert "pull_request" in deploy and "refs/heads/main" in deploy and "HF_SPACE" in deploy


def test_registered_datasets_name_their_version_hash_and_manifest():
    registry = _read_yaml(ROOT / "data" / "registry.yaml")
    assert set(registry["datasets"]) == {"ped2", "avenue"}
    for name, dataset in registry["datasets"].items():
        assert dataset["status"] == "registered"
        assert dataset["sha256_manifest"] == f"data/manifests/{name}.json"
        assert len(dataset["content_sha256"]) == 64
        assert dataset["dvc_pointer"] == f"dvc.lock (stage ingest_{name})"
        assert dataset["license_review"] == "pending"      # the benchmarks' terms are research-only


def test_only_released_files_back_a_release_claim():
    registry = _read_yaml(ROOT / "models" / "registry.yaml")
    for model in registry["models"]:
        if "release" in model:
            assert model["stage"] in {"production", "candidate"}, model["name"]
            assert model["release"]["tag"] == f"model-{model['name']}-v{model['version']}"
        if model["stage"] == "production":
            assert "calibration" in model, f"{model['name']} cannot be served without a calibration"


def test_eda_and_ingest_stages_track_their_code_and_data():
    stages = _read_yaml(ROOT / "dvc.yaml")["stages"]
    for name in ("ped2", "avenue"):
        eda, ingest = stages[f"eda_{name}"], stages[f"ingest_{name}"]
        assert "src/analysis/eda.py" in eda["deps"] and f"dataset/{name}" in eda["deps"]
        assert any("frame_labels_" in item for item in eda["deps"])
        assert {"data/sources.yaml", "scripts/ingest.py"} <= set(ingest["deps"])
        assert f"dataset/{name}" in ingest["outs"]
