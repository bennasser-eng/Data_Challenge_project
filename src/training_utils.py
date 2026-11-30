"""Script with all utils to train models"""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline


def completion_times(data):
    """cleaned_data.csv has no END_DATE_UT, but target_reg = END_DATE_UT - SUBMIT_DATE_UT in hours."""
    submitted = pd.to_datetime(data["SUBMIT_DATE_UT"])
    return submitted, submitted + pd.to_timedelta(data["target_reg"], unit="h")


def temporal_split(submitted, completed, test_size):
    """Chronological train/test split (data must be sorted by submit date).
    Training keeps only tickets already closed when the test period starts,
    since later outcomes would not be known yet."""
    split = int(len(submitted) * (1 - test_size))
    rows = np.arange(len(submitted))
    train = rows[(rows < split) & (completed.to_numpy() < submitted.iloc[split])]
    return train, rows[split:]


def temporal_folds(submitted, completed, n_splits=3):
    """TimeSeriesSplit folds where each fit set keeps only tickets closed before its validation set starts."""
    folds = []
    for fit, valid in TimeSeriesSplit(n_splits=n_splits).split(submitted):
        fit = fit[completed.to_numpy()[fit] < submitted.iloc[valid[0]]]
        folds.append((fit, valid))
    return folds


def _fit_params_for(pipeline, fit_params):
    """Keep the fit parameters of steps this pipeline has (Dummy models have no 'historic' step)."""
    return {
        key: value
        for key, value in fit_params.items()
        if key.split("__")[0] in pipeline.named_steps
    }


# cross validation to tune parameters
def tune_models(
    X_train, y_train, models_dict, param_grids, cv_strategy, scoring_metric, **fit_params
):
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


# Retrain model with the best configuration pof params on all training data
def retrain_best_models(X_train, y_train, models_dict, best_configs, **fit_params):
    fitted_models = {}

    for name, base_pipeline in models_dict.items():
        print(f"[*] Re-traîning : {name}...")
        pipeline_to_retrain = clone(base_pipeline)
        pipeline_to_retrain.set_params(**best_configs[name]["best_params"])
        pipeline_to_retrain.fit(
            X_train, y_train, **_fit_params_for(pipeline_to_retrain, fit_params)
        )
        fitted_models[name] = pipeline_to_retrain

    return fitted_models


# Evaluate model on test data
def evaluate_models(fitted_models, X_train, y_train, X_test, y_test, metrics_dict):
    """metrics_dict : Dictionnary with { "Name of metric": callable_metric_function }"""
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

        results.append(model_scores)
    return pd.DataFrame(results)
