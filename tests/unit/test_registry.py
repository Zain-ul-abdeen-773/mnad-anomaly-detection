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
