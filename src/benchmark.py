"""Benchmark runner shared by the classification and regression tasks."""

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    f1_score,
    mean_absolute_error,
    precision_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.pipeline import Pipeline

from src.models import (
    FEATURE_COLUMNS,
    clf_param_grids,
    clf_pipelines,
    reg_param_grids,
    reg_pipelines,
)
from src.training_utils import (
    completion_times,
    evaluate_models,
    retrain_best_models,
    temporal_folds,
    temporal_split,
    tune_models,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_data.csv"
RESULTS_DIR = PROJECT_ROOT / "results"
TEST_SIZE = 0.17  # the latest 17% of tickets are the test set
N_SPLITS = 3

Metric = Callable[[np.ndarray, np.ndarray], float]


@dataclass(frozen=True)
class Task:
    """Everything that differs between the classification and regression benchmarks."""

    name: str
    target: str
    pipelines: dict[str, Pipeline]
    param_grids: dict[str, Any]
    scoring: str
    metrics: dict[str, Metric]
    report_columns: list[str]
    sort_by: str
    ascending: bool
    # Metrics computed on the score of class 1 rather than the predicted label.
    score_metrics: dict[str, Metric] = field(default_factory=dict)


CLASSIFICATION = Task(
    name="classification",
    target="target_clf",
    pipelines=clf_pipelines,
    param_grids=clf_param_grids,
    scoring="f1_macro",
    metrics={
        "F1": lambda y_true, y_pred: f1_score(y_true, y_pred, average="macro"),
        "Precision": lambda y_true, y_pred: precision_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "Recall": lambda y_true, y_pred: recall_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
    },
    score_metrics={"ROC_AUC": roc_auc_score},
    report_columns=[
        "model_name",
        "F1_train",
        "F1_test",
        "ROC_AUC_test",
        "Precision_test",
        "Recall_test",
    ],
    sort_by="F1_test",
    ascending=False,
)

REGRESSION = Task(
    name="regression",
    target="target_reg",
    pipelines=reg_pipelines,
    param_grids=reg_param_grids,
    scoring="neg_mean_absolute_error",
    metrics={"MAE": mean_absolute_error, "RMSE": root_mean_squared_error},
    report_columns=["model_name", "MAE_train", "MAE_test", "RMSE_train", "RMSE_test"],
    sort_by="MAE_test",
    ascending=True,
)


def run_benchmark(
    task: Task,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    cv_folds: list[tuple[np.ndarray, np.ndarray]],
    completed_at: np.ndarray,
    models: dict[str, Pipeline] | None = None,
) -> pd.DataFrame:
    """Tune each model with cross-validation, retrain it on all training data, then score it."""
    models = models or task.pipelines
    # Completion times feed the requester history; they are not a model feature.
    fit_params = {"historic__completed_at": completed_at}

    print("\n=== Phase 1 : TUNING (Cross Validation) ===")
    optimal_configs = tune_models(
        X_train,
        y_train,
        models_dict=models,
        param_grids=task.param_grids,
        cv_strategy=cv_folds,
        scoring_metric=task.scoring,
        **fit_params,
    )

    print("\n=== Phase 2 : RETRAINING (on training data) ===")
    final_models = retrain_best_models(
        X_train, y_train, models_dict=models, best_configs=optimal_configs, **fit_params
    )

    print("\n=== Phase 3 : EVALUATION ===")
    return evaluate_models(
        fitted_models=final_models,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        metrics_dict=task.metrics,
        score_metrics_dict=task.score_metrics,
    )


def main(task: Task, argv: Sequence[str] | None = None) -> pd.DataFrame:
    """Command-line entry point: load the cleaned data, split it by date and run the benchmark."""
    parser = argparse.ArgumentParser(description=f"Run the {task.name} benchmark.")
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(task.pipelines),
        default=list(task.pipelines),
        help="models to run (default: all)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=RESULTS_DIR / f"{task.name}.csv",
        help="CSV file for the results (default: %(default)s)",
    )
    args = parser.parse_args(argv)

    # The cleaned data is sorted by SUBMIT_DATE_UT.
    data = pd.read_csv(DATA_PATH)
    submitted, completed = completion_times(data)
    train_rows, test_rows = temporal_split(submitted, completed, test_size=TEST_SIZE)
    train, test = data.iloc[train_rows], data.iloc[test_rows]
    cv_folds = temporal_folds(
        submitted.iloc[train_rows], completed.iloc[train_rows], n_splits=N_SPLITS
    )

    results = run_benchmark(
        task,
        train[FEATURE_COLUMNS],
        train[task.target],
        test[FEATURE_COLUMNS],
        test[task.target],
        cv_folds,
        completed.iloc[train_rows].to_numpy(),
        models={name: task.pipelines[name] for name in args.models},
    ).sort_values(task.sort_by, ascending=task.ascending)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output, index=False)

    print("\n PERFORMANCES:")
    print(results[task.report_columns].to_string(index=False))
    print(f"\nAll metrics saved to {args.output}")
    return results


def run_classification() -> None:
    """`uv run clf-benchmark`"""
    main(CLASSIFICATION)


def run_regression() -> None:
    """`uv run reg-benchmark`"""
    main(REGRESSION)
