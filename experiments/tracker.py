"""MLflow experiment tracking utilities."""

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
    """Initialize MLflow tracking with Databricks backend."""
    uri = tracking_uri or TRACKING_URI
    exp_id = experiment_id or DEFAULT_EXPERIMENT_ID

    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment_id=exp_id)

    experiment = mlflow.get_experiment(exp_id)
    logger.info("Tracking URI: %s", uri)
    logger.info("Experiment: %s (ID: %s)", experiment.name, experiment.experiment_id)
    return experiment


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load a YAML experiment configuration."""
    with open(config_path) as f:
        return yaml.safe_load(f)


def log_config(config: dict[str, Any]) -> None:
    """Log all config parameters to MLflow."""
    for key, value in config.items():
        if isinstance(value, dict):
            for sub_key, sub_value in value.items():
                mlflow.log_param(f"{key}.{sub_key}", sub_value)
        else:
            mlflow.log_param(key, value)


def start_run(
    experiment_name: str,
    config: dict[str, Any] | None = None,
    tags: dict[str, str] | None = None,
) -> mlflow.ActiveRun:
    """Start a MLflow run with config and tags."""
    if config:
        log_config(config)
    if tags:
        mlflow.set_tags(tags)
    return mlflow.start_run(run_name=experiment_name)
