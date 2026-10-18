# Contributing

## Repository Layout

```
experiments/     # Experiment scripts (Python)
configs/         # YAML configs, one per experiment
models/          # Model definitions and loading utilities
data/            # Pipeline outputs (gitignored — do not commit)
outputs/         # Experiment outputs (gitignored — do not commit)
docs/            # Research notes, experiment design, logs
```

## Python Environment

```bash
uv sync                          # Install all dependencies
source .venv/bin/activate        # Activate environment
```

Use `uv add <package>` to add dependencies. Never edit `pyproject.toml` by hand.

## Experiment Workflow

1. Create a YAML config in `configs/` (copy `baseline.yaml` as a template)
2. Write or update the experiment script in `experiments/`
3. Log to MLflow using `experiments/log.py` — nothing is automatic
4. Commit the script and config, not the outputs

```python
from experiments.log import start_session, log_metrics, log_artifact, end_session

start_session("my_experiment")
log_metrics({"map50": 0.72})
log_artifact("results.csv")
end_session()
```

## Git Conventions

- One logical change per commit
- Commit message: `<verb> <what>` (e.g. "Add YOLOv8 evaluation script", "Fix data split ratio")
- Do not commit: `data/`, `outputs/`, `.env`, model weights, or large files
- Branch for non-trivial changes: `git checkout -b exp/your-experiment`

## Adding a Dependency

```bash
uv add transformers
git add pyproject.toml uv.lock
git commit -m "Add transformers dependency"
```

## Data & Models

Raw data and model weights live outside this repo (or in `data/` / `models/` which are gitignored). Document where they come from and how to reproduce them in `docs/`.

## MLflow

All experiments are tracked in MLflow under the configured Databricks experiment. Set these env vars before running:

```bash
export MLFLOW_TRACKING_URI=databricks://dev
export MLFLOW_EXPERIMENT_ID=2114960889267200
```

Or copy `.env.example` to `.env` and fill in your values.
