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
