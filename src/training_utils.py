"""Script with all utils to train models"""

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline

Fold = tuple[np.ndarray, np.ndarray]


def completion_times(data: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """cleaned_data.csv has no END_DATE_UT, but target_reg = END_DATE_UT - SUBMIT_DATE_UT in hours."""
    submitted = pd.to_datetime(data["SUBMIT_DATE_UT"])
    return submitted, submitted + pd.to_timedelta(data["target_reg"], unit="h")


def temporal_split(
    submitted: pd.Series, completed: pd.Series, test_size: float
) -> tuple[np.ndarray, np.ndarray]:
    """Chronological train/test split (data must be sorted by submit date).
    Training keeps only tickets already closed when the test period starts,
    since later outcomes would not be known yet."""
    split = int(len(submitted) * (1 - test_size))
    rows = np.arange(len(submitted))
    train = rows[(rows < split) & (completed.to_numpy() < submitted.iloc[split])]
    return train, rows[split:]


def temporal_folds(submitted: pd.Series, completed: pd.Series, n_splits: int = 3) -> list[Fold]:
    """TimeSeriesSplit folds where each fit set keeps only tickets closed before its validation set starts."""
    closed = completed.to_numpy()
    return [
        (fit[closed[fit] < submitted.iloc[valid[0]]], valid)
        for fit, valid in TimeSeriesSplit(n_splits=n_splits).split(submitted)
    ]


def _fit_params_for(pipeline: Pipeline, fit_params: dict[str, Any]) -> dict[str, Any]:
    """Keep the fit parameters of steps this pipeline has (Dummy models have no 'historic' step)."""
    return {
        key: value
        for key, value in fit_params.items()
        if key.split("__")[0] in pipeline.named_steps
    }


# cross validation to tune parameters
def tune_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    models_dict: dict[str, Pipeline],
    param_grids: dict[str, Any],
    cv_strategy: list[Fold],
    scoring_metric: str,
    **fit_params: Any,
) -> dict[str, dict[str, Any]]:
    """scoring_metric: e.g 'f1_macro' or 'neg_mean_absolute_error'"""
    best_configs = {}

    for name, base_pipeline in models_dict.items():
        print(f"[*] Tuning : {name}...")
        pipeline_to_tune = clone(base_pipeline)

        grid_search = GridSearchCV(
            estimator=pipeline_to_tune,
            param_grid=param_grids.get(name, {}),
            scoring=scoring_metric,
            cv=cv_strategy,
            n_jobs=-1,
            refit=False,
            error_score="raise",
        )

        grid_search.fit(X_train, y_train, **_fit_params_for(pipeline_to_tune, fit_params))

        best_configs[name] = {
            "best_params": grid_search.best_params_,
            "best_cv_score": grid_search.best_score_,
        }
    return best_configs


# Retrain model with the best configuration of params on all training data
def retrain_best_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    models_dict: dict[str, Pipeline],
    best_configs: dict[str, dict[str, Any]],
    **fit_params: Any,
) -> dict[str, Pipeline]:
    fitted_models = {}

    for name, base_pipeline in models_dict.items():
        print(f"[*] Retraining : {name}...")
        pipeline_to_retrain = clone(base_pipeline)
        pipeline_to_retrain.set_params(**best_configs[name]["best_params"])
        pipeline_to_retrain.fit(
            X_train, y_train, **_fit_params_for(pipeline_to_retrain, fit_params)
        )
        fitted_models[name] = pipeline_to_retrain

    return fitted_models


def positive_class_scores(model: Pipeline, X: pd.DataFrame) -> np.ndarray:
    """Score of class 1 for ranking metrics such as ROC-AUC: the probability when the
    model has one, otherwise the decision function (SVC without probability=True)."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


# Evaluate model on test data
def evaluate_models(
    fitted_models: dict[str, Pipeline],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    metrics_dict: dict[str, Callable[[Any, Any], float]],
    score_metrics_dict: dict[str, Callable[[Any, Any], float]] | None = None,
) -> pd.DataFrame:
    """metrics_dict : Dictionnary with { "Name of metric": callable_metric_function }
    computed on the predicted labels or values.
    score_metrics_dict : same, computed on positive_class_scores (classification only)."""
    results = []

    for name, model in fitted_models.items():
        pred_train = model.predict(X_train)
        pred_test = model.predict(X_test)

        # Initialization of result
        model_scores = {"model_name": name}

        # Compute of metrics
        for metric_name, metric_func in metrics_dict.items():
            model_scores[f"{metric_name}_train"] = metric_func(y_train, pred_train)
            model_scores[f"{metric_name}_test"] = metric_func(y_test, pred_test)

        if score_metrics_dict:
            score_train = positive_class_scores(model, X_train)
            score_test = positive_class_scores(model, X_test)
            for metric_name, metric_func in score_metrics_dict.items():
                model_scores[f"{metric_name}_train"] = metric_func(y_train, score_train)
                model_scores[f"{metric_name}_test"] = metric_func(y_test, score_test)

        results.append(model_scores)
    return pd.DataFrame(results)
