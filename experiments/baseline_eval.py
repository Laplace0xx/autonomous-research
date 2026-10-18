"""Baseline evaluation: pre-trained model on African road data.

Usage:
    uv run python experiments/baseline_eval.py --config configs/baseline.yaml
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import mlflow

# Add repo root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.tracker import load_config, setup_tracking, start_run

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Baseline evaluation")
    parser.add_argument("--config", default="configs/baseline.yaml", help="Path to config YAML")
    args = parser.parse_args()

    config = load_config(args.config)

    setup_tracking()

    with start_run(
        experiment_name=config["experiment"]["name"],
        config=config,
        tags={"stage": "baseline", "team": "autonomous-research"},
    ):
        logger.info("Starting baseline evaluation: %s", config["experiment"]["name"])
        logger.info("Model: %s", config["model"]["name"])
        logger.info("Data: %s", config["data"]["test_manifest"])

        # TODO: Load model, run evaluation, log metrics
        # model = load_model(config["model"])
        # results = evaluate(model, config["data"])
        # mlflow.log_metrics(results)

        mlflow.log_artifact(args.config)
        logger.info("Run complete. Check MLflow for results.")


if __name__ == "__main__":
    main()
