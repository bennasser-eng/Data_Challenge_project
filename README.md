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

## Run the benchmarks with Docker

```
docker build -t easyvista-benchmark .
docker run -v ./results:/app/results easyvista-benchmark
docker run -v ./results:/app/results easyvista-benchmark python benchmark/run_classification_benchmark.py
```

The image runs the regression benchmark by default and writes its CSV to the mounted
`results/` folder. It installs `requirements.txt`, which pins only the packages the
benchmarks need. `requirement.txt` is the full list for working locally.

## Changing dependencies

Dependencies are listed in `pyproject.toml`. After changing them, update the lock file
and both requirement files so pip, uv and Docker users stay in sync:

```
uv lock
uv export --all-extras --no-dev --no-hashes --format requirements-txt -o requirement.txt
uv export --no-dev --no-hashes --no-emit-project --format requirements-txt -o requirements.txt
```

## Lint and format

```
pip install ruff
ruff check .
ruff format .
```
