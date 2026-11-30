# Data_Challenge_project
data challenge

## Setup

From the project folder, in a virtual environment (Python 3.11 or newer):

```
python -m venv venv
venv\Scripts\activate          (macOS/Linux: source venv/bin/activate)
pip install -r requirement.txt
```

`requirement.txt` pins the exact versions of every package, so everyone gets the same
results. Its first line, `-e .`, installs this project, which lets the scripts
import `src` from any folder.

With [uv](https://docs.astral.sh/uv/) instead: `uv sync --all-extras` does the same
from `uv.lock`, and you can prefix the commands below with `uv run`.

## Run the benchmarks

```
python benchmark/run_classification_benchmark.py
python benchmark/run_regression_benchmark.py
```

Add `--models` to run only some models, e.g. `--models LogisticRegression LightGBM`.
SVC and SVR are much slower than the others. All metrics are saved to
`results/classification.csv` and `results/regression.csv` (change with `--output`).
The installed `clf-benchmark` and `reg-benchmark` commands do the same.

Other scripts: `python -m src.auto_ml` (AutoGluon) and
`python -m src.boruta_feature_selection` (Boruta).

## Changing dependencies

Dependencies are listed in `pyproject.toml`. After changing them, update both pinned
files so pip and uv users stay in sync:

```
uv lock
uv export --all-extras --no-dev --no-hashes --format requirements-txt -o requirement.txt
```

## Lint and format

```
pip install ruff
ruff check .
ruff format .
```
