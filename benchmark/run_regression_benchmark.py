"""
Script of benchmark regression.
"""

import argparse
import os
import sys

import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.append(project_root)

from src.models import FEATURE_COLUMNS, reg_param_grids, reg_pipelines
from src.training_utils import (
    completion_times,
    evaluate_models,
    retrain_best_models,
    temporal_folds,
    temporal_split,
    tune_models,
)

DATA_PATH = os.path.join(project_root, "data", "processed", "cleaned_data.csv")

# Metrics
reg_metrics = {
    "MAE": lambda y_true, y_pred: mean_absolute_error(y_true, y_pred),
    "RMSE": lambda y_true, y_pred: root_mean_squared_error(y_true, y_pred),
}


def run_benchmark(X_train, y_train, X_test, y_test, cv_folds, completed_at, models=None):

    models = models or reg_pipelines
    # Completion times feed the requester history; they are not a model feature.
    fit_params = {"historic__completed_at": completed_at}

    # Executing the pipeline
    print("\n=== Phase 1 : TUNING (Cross Validation) ===")
    optimal_configs = tune_models(
        X_train,
        y_train,
        models_dict=models,
        param_grids=reg_param_grids,
        cv_strategy=cv_folds,
        scoring_metric="neg_mean_absolute_error",
        **fit_params,
    )

    print("\n=== Phase 2 : RETRAINING (on training data) ===")
    final_models = retrain_best_models(
        X_train, y_train, models_dict=models, best_configs=optimal_configs, **fit_params
    )

    print("\n=== Phase 3 : EVALUATION ===")
    results = evaluate_models(
        fitted_models=final_models,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        metrics_dict=reg_metrics,
    )

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(reg_pipelines),
        default=list(reg_pipelines),
        help="models to run (default: all)",
    )
    args = parser.parse_args()

    # Load data (sorted by SUBMIT_DATE_UT)
    data = pd.read_csv(DATA_PATH)
    submitted, completed = completion_times(data)

    # Temporal split: the latest 17% of tickets are the test set
    train_rows, test_rows = temporal_split(submitted, completed, test_size=0.17)
    train, test = data.iloc[train_rows], data.iloc[test_rows]
    cv_folds = temporal_folds(submitted.iloc[train_rows], completed.iloc[train_rows], n_splits=3)

    # Executing the benchmark
    results = run_benchmark(
        train[FEATURE_COLUMNS],
        train["target_reg"],
        test[FEATURE_COLUMNS],
        test["target_reg"],
        cv_folds,
        completed.iloc[train_rows].to_numpy(),
        models={name: reg_pipelines[name] for name in args.models},
    )

    # Performances
    print("\n PERFORMANCES:")
    colonnes = ["model_name", "MAE_train", "MAE_test", "RMSE_train", "RMSE_test"]

    print(results[colonnes].sort_values(by="MAE_test", ascending=True).to_string(index=False))
