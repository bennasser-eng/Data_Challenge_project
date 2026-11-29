# Data_Challenge_project
data challenge

## Run the benchmarks with uv

```
uv venv --python 3.12
uv pip install pandas scikit-learn lightgbm
uv run --no-project python benchmark/run_classification_benchmark.py
uv run --no-project python benchmark/run_regression_benchmark.py
```

Add `--models` to run only some models, e.g. `--models LogisticRegression LightGBM`. SVC and SVR are much slower than the others.
