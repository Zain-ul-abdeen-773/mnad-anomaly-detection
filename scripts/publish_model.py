"""Publish a measured checkpoint to an MLflow tracking/model registry server."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from pathlib import Path
from typing import Any

import torch

from src.models.mnad import MNAD
from src.utils.io import load_checkpoint


def _flatten_parameters(prefix: str, values: dict[str, Any]) -> dict[str, str]:
    flattened = {}
    for key, value in values.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict):
            flattened.update(_flatten_parameters(name, value))
        else:
            flattened[name] = json.dumps(value, sort_keys=True) if isinstance(
                value, (list, tuple, bool, type(None))
            ) else str(value)
    return flattened


def publish_model(
    checkpoint_path: str | Path,
    metrics_path: str | Path,
    run_name: str,
    registered_model_name: str | None = None,
    alias: str = "candidate",
) -> dict[str, str]:
    """Log a completed run and register its model, refusing unmeasured results."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", run_name):
        raise ValueError("run_name must be a simple run-folder name.")
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI")
    if not tracking_uri:
        raise EnvironmentError(
            "Set MLFLOW_TRACKING_URI to an authorized tracking server before publishing."
        )
    checkpoint_path = Path(checkpoint_path)
    metrics_path = Path(metrics_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if not metrics_path.is_file():
        raise FileNotFoundError(f"Measured metrics file not found: {metrics_path}")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    if not isinstance(metrics, dict):
        raise ValueError("Measured metrics must be a JSON object.")
    auc = metrics.get("auc")
    if isinstance(auc, bool) or not isinstance(auc, (int, float)):
        raise ValueError("Cannot register a model without a measured numeric AUC.")
    if not 0.0 <= auc <= 1.0:
        raise ValueError("Measured AUC must be finite and within [0, 1].")
    for key, value in metrics.items():
        if isinstance(value, float):
            if not math.isfinite(value):
                raise ValueError(f"Metric {key!r} must be finite before publishing.")
    if metrics.get("dataset") is None or metrics.get("variant") is None:
        raise ValueError("Metrics must identify the dataset and model variant.")

    import mlflow
    from mlflow import MlflowClient

    device = torch.device("cpu")
    checkpoint = load_checkpoint(checkpoint_path, device)
    config = checkpoint.get("config")
    if not isinstance(config, dict):
        raise ValueError("Checkpoint is missing its experiment configuration.")
    model = MNAD(
        variant=config["variant"],
        num_items=int(config["num_items"]),
        fdim=int(config["fdim"]),
        tau=float(config.get("tau", 1.0)),
        use_memory=bool(config["use_memory"]),
        margin=float(config.get("margin", 1.0)),
        distance=str(config.get("distance", "mse")),
    )
    model.load_state_dict(checkpoint["model"])
    model.eval()

    mode = "mem" if config["use_memory"] else "nomem"
    model_name = registered_model_name or (
        f"mnad-{config['dataset']}-{config['variant']}-{mode}"
    )
    tracking_experiment = os.environ.get(
        "MLFLOW_EXPERIMENT_NAME", "mnad-anomaly-detection"
    )
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(tracking_experiment)
    client = MlflowClient(tracking_uri=tracking_uri)
    with mlflow.start_run(run_name=run_name) as active_run:
        mlflow.set_tags(
            {
                "dataset": str(config["dataset"]),
                "variant": str(config["variant"]),
                "memory_mode": mode,
                "run_name": run_name,
                "artifact_policy": "authorized-data-only",
            }
        )
        mlflow.log_params(_flatten_parameters("config", config))
        mlflow.log_param("source_checkpoint", str(checkpoint_path))
        for key, value in metrics.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                mlflow.log_metric(key, float(value))
        mlflow.log_dict(config, "experiment_config.json")
        mlflow.log_dict(metrics, "evaluation_metrics.json")
        mlflow.pytorch.log_model(
            model,
            artifact_path="model",
            registered_model_name=model_name,
        )

    versions = client.search_model_versions(f"name='{model_name}'")
    matching = [version for version in versions if version.run_id == active_run.info.run_id]
    if not matching:
        raise RuntimeError(
            f"MLflow did not create a registry version for {model_name}."
        )
    version = max(matching, key=lambda item: int(item.version))
    client.set_registered_model_alias(model_name, alias, version.version)
    return {
        "experiment_name": tracking_experiment,
        "run_id": active_run.info.run_id,
        "registered_model_name": model_name,
        "model_version": str(version.version),
        "alias": alias,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--metrics", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--registered-model-name", default=None)
    parser.add_argument("--alias", default="candidate")
    args = parser.parse_args()
    result = publish_model(
        args.checkpoint,
        args.metrics,
        args.run_name,
        args.registered_model_name,
        args.alias,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
