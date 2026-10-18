# autonomous-research
Generalization of frontier autonomous driving models in African contexts.

## Setup

```bash
# Install dependencies (Python 3.12 via uv)
uv sync

# Activate environment
source .venv/bin/activate
```

## Configuration

Copy `.env` and ensure Databricks credentials are configured:

```bash
export MLFLOW_TRACKING_URI=databricks://dev
export MLFLOW_EXPERIMENT_ID=2114960889267200
```

## Running Experiments

```bash
# Baseline evaluation
uv run python experiments/baseline_eval.py --config configs/baseline.yaml
```

All runs are tracked in MLflow under the configured Databricks experiment.

## Repository Structure

```
experiments/     # Experiment scripts (baseline_eval.py, etc.)
configs/         # YAML configs per experiment
models/          # Model definitions / loading utilities
data/            # Data pipeline outputs (gitignored)
outputs/         # Experiment outputs (gitignored)
docs/            # Research notes and logs
```

## Research Notes

See `.notes/NOTES.md` for the problem statement and `docs/` for research direction.
