import json

import pytest

from scripts.publish_model import publish_model


def test_model_publishing_requires_explicit_tracking_uri(monkeypatch, tmp_path):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    with pytest.raises(EnvironmentError, match="MLFLOW_TRACKING_URI"):
        publish_model(
            tmp_path / "missing.pt",
            tmp_path / "missing_metrics.json",
            run_name="not-a-run",
        )


def test_model_publishing_rejects_path_like_run_names(monkeypatch, tmp_path):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "not-used-with-invalid-name")
    with pytest.raises(ValueError, match="simple run-folder name"):
        publish_model(
            tmp_path / "missing.pt",
            tmp_path / "missing_metrics.json",
            run_name="../outside",
        )


@pytest.mark.parametrize("auc", [True, float("nan"), 1.1])
def test_model_publishing_rejects_invalid_auc_before_registry_access(
    monkeypatch, tmp_path, auc
):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "not-used-with-invalid-metrics")
    checkpoint = tmp_path / "last.pt"
    checkpoint.write_bytes(b"synthetic placeholder")
    metrics = tmp_path / "metrics.json"
    metrics.write_text(
        json.dumps({"auc": auc, "dataset": "ped2", "variant": "pred"}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="AUC"):
        publish_model(checkpoint, metrics, run_name="valid-run")
