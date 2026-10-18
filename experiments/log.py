"""Manual MLflow logging — log only what you explicitly choose to store.

Usage:
    from experiments.log import start_session, log_trace, log_metrics, log_artifact, end_session
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import mlflow
import yaml

logger = logging.getLogger(__name__)

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "databricks://dev")
DEFAULT_EXPERIMENT_ID = os.getenv("MLFLOW_EXPERIMENT_ID", "2114960889267200")


def setup_tracking(
    tracking_uri: str | None = None,
    experiment_id: str | None = None,
) -> mlflow.entities.Experiment:
    """Initialize MLflow tracking. Call once at the start of your script."""
    uri = tracking_uri or TRACKING_URI
    exp_id = experiment_id or DEFAULT_EXPERIMENT_ID

    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment_id=exp_id)

    experiment = mlflow.get_experiment(exp_id)
    logger.info("Tracking URI: %s", uri)
    logger.info("Experiment: %s (ID: %s)", experiment.name, experiment.experiment_id)
    return experiment


def start_session(run_name: str, tags: dict[str, str] | None = None) -> mlflow.ActiveRun:
    """Start a MLflow run. Nothing is logged until you explicitly call log_* functions."""
    if tags:
        mlflow.set_tags(tags)
    return mlflow.start_run(run_name=run_name)


def end_session() -> None:
    """End the current MLflow run."""
    mlflow.end_run()


def log_trace(name: str, inputs: Any, outputs: Any, metadata: dict[str, Any] | None = None) -> None:
    """Log a custom trace with explicit inputs and outputs.

    Args:
        name: Name of the trace/operation
        inputs: What went in (dict, list, string, etc.)
        outputs: What came out
        metadata: Optional key-value metadata to attach
    """
    with mlflow.start_span(name=name) as span:
        span.set_inputs(inputs)
        span.set_outputs(outputs)
        if metadata:
            for key, value in metadata.items():
                span.set_attribute(key, value)


def log_metrics(metrics: dict[str, float], step: int | None = None) -> None:
    """Log metrics to the current run."""
    mlflow.log_metrics(metrics, step=step)


def log_params(params: dict[str, Any]) -> None:
    """Log parameters to the current run."""
    mlflow.log_params(params)


def log_artifact(name: str, path: str | Path) -> None:
    """Log a file artifact to the current run."""
    mlflow.log_artifact(str(path), artifact_path=name)


def log_config(config_path: str | Path) -> None:
    """Log a YAML config file as an artifact and register its keys as params."""
    with open(config_path) as f:
        config = yaml.safe_load(f)
    for key, value in config.items():
        if isinstance(value, dict):
            for sub_key, sub_value in value.items():
                mlflow.log_param(f"{key}.{sub_key}", sub_value)
        else:
            mlflow.log_param(key, value)
    mlflow.log_artifact(str(config_path))
