# Data_Challenge_project
data challenge

## Setup

Install [uv](https://docs.astral.sh/uv/), then from the project folder:

```
uv sync
```

This creates `.venv` with the versions pinned in `uv.lock`. Optional extras:
`uv sync --extra notebooks` (EDA notebooks), `--extra boruta` (feature selection),
`--extra automl` (AutoGluon). Add a dependency with `uv add <package>`.

## Run the benchmarks

```
uv run benchmark/run_classification_benchmark.py
uv run benchmark/run_regression_benchmark.py
```

Add `--models` to run only some models, e.g. `--models LogisticRegression LightGBM`.
SVC and SVR are much slower than the others.

## Lint and format

```
uv run ruff check .
uv run ruff format .
```
