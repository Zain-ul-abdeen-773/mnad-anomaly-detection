from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]


def _read_yaml(path: Path):
    return yaml.load(path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)


def test_workflows_do_not_launch_project_jobs_on_push():
    for path in (ROOT / ".github" / "workflows").glob("*.yml"):
        workflow = _read_yaml(path)
        triggers = workflow.get("on", workflow.get(True, {}))
        if "push" in triggers:
            assert path.name == "release.yml"
            assert triggers["push"].get("tags") == ["v*.*.*"]
            assert "branches" not in triggers["push"]
        assert "workflow_dispatch" in triggers or "pull_request" in triggers


def test_dataset_registry_explicitly_marks_unknown_versions():
    registry = _read_yaml(ROOT / "data" / "registry.yaml")
    assert set(registry["datasets"]) == {"ped2", "avenue"}
    for dataset in registry["datasets"].values():
        assert dataset["status"] == "not_registered"
        assert dataset["version"] == "null"
        assert dataset["license_review"] == "pending"


def test_model_registry_does_not_claim_published_models():
    registry = _read_yaml(ROOT / "models" / "registry.yaml")
    assert registry["registry"]["provider"] == "mlflow"
    assert registry["models"] == []


def test_dvc_eda_stage_tracks_data_code_and_label_dependencies():
    pipeline = _read_yaml(ROOT / "dvc.yaml")
    stage = pipeline["stages"]["eda"]
    assert "src/analysis/eda.py" in stage["deps"]
    assert "data/registry.yaml" in stage["deps"]
    assert any("frame_labels_" in item for item in stage["deps"])
    assert stage["outs"]
