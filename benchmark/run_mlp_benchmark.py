"""
Neural network (MLP) vs LightGBM, on the same setup as the team benchmarks.

Setup (identical to run_classification_benchmark.py / run_regression_benchmark.py):
- data/processed/cleaned_data.csv, chronological split (last 17% = test)
- training tickets that end after the test cutoff are removed (no future information)
- nb_actions and LAST_DONE_BY_ID are not used (data leakage)
- requester history from src/transformers.HistoriqueSubID (fitted on train only)

Precautions specific to neural networks:
- inputs are prepared: log of the heavy-tailed durations, one-hot for urgency /
  weekday / hour, standard scaling of everything
- hyperparameters chosen with TimeSeriesSplit (chronological), never a random split
- scikit-learn's built-in early stopping is OFF (it uses a RANDOM validation split)
- MLPClassifier has no class_weight: the decision threshold is tuned on the last 15%
  of the training period (chronological) to maximise F1 macro, for BOTH models
- results averaged over several random seeds (a network varies from run to run)

Run from the repository root:
    python benchmark/run_mlp_benchmark.py
"""

import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (average_precision_score, f1_score, mean_absolute_error,
                             roc_auc_score, root_mean_squared_error)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit, train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.append(project_root)

from src.models import clf_pipelines, reg_pipelines
from src.transformers import HistoriqueSubID

warnings.filterwarnings("ignore", category=ConvergenceWarning)

SEEDS = [0, 1, 2, 3, 4]
LOG_COLS = ["allowed_time", "SLA_DELAY"]                     # heavy-tailed: log1p then scale
ONEHOT_COLS = ["URGENCY_VALUE", "submit_dayofweek", "submit_hour"]
MLP_GRID = {
    "model__hidden_layer_sizes": [(64, 32), (128, 64)],
    "model__alpha": [1e-4, 1e-3, 1e-2],                     # L2 regularisation
}


# ---------------------------------------------------------------- data (team setup)
def load_split():
    data = pd.read_csv(os.path.join(project_root, "data", "processed", "cleaned_data.csv"))
    X = data.drop(columns=["target_clf", "target_reg", "target_reg_log", "nb_actions", "LAST_DONE_BY_ID"])
    y_clf, y_reg = data["target_clf"], data["target_reg"]

    X_tr, X_te, yc_tr, yc_te, yr_tr, yr_te = train_test_split(X, y_clf, y_reg, test_size=0.17, shuffle=False)
    cutoff = pd.to_datetime(X_te["SUBMIT_DATE_UT"]).min()
    keep = pd.to_datetime(X_tr["SUBMIT_DATE_UT"]) + pd.to_timedelta(yr_tr, unit="h") <= cutoff
    X_tr, yc_tr, yr_tr = X_tr[keep], yc_tr[keep], yr_tr[keep]
    return (X_tr.drop(columns="SUBMIT_DATE_UT"), X_te.drop(columns="SUBMIT_DATE_UT"),
            yc_tr, yc_te, np.log1p(yr_tr), yr_te)


# ---------------------------------------------------------------- MLP pipelines
def preprocessing(history_cols):
    """Input preparation for a neural network (applied after the requester history step)."""
    log_scale = Pipeline([("log", FunctionTransformer(np.log1p)), ("scale", StandardScaler())])
    return ColumnTransformer([
        ("log", log_scale, LOG_COLS),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ONEHOT_COLS),
        ("history", StandardScaler(), history_cols),
    ], remainder=StandardScaler())


def mlp_pipeline(task, seed):
    history_cols = (["submitter_viol_rate", "submitter_known"] if task == "clf"
                    else ["submitter_mean_dur", "submitter_std_dur", "submitter_known"])
    model = (MLPClassifier if task == "clf" else MLPRegressor)(
        hidden_layer_sizes=(64, 32), activation="relu", solver="adam", learning_rate_init=1e-3,
        batch_size=256, max_iter=60, early_stopping=False, random_state=seed)
    return Pipeline([
        ("historic", HistoriqueSubID()),
        ("prep", preprocessing(history_cols)),
        ("model", model),
    ])


# ---------------------------------------------------------------- helpers
def tune_threshold(pipe, X_tr, y_tr):
    """F1-macro-optimal threshold, learned on the last 15% of the training period."""
    X_fit, X_val, y_fit, y_val = train_test_split(X_tr, y_tr, test_size=0.15, shuffle=False)
    proba = clone(pipe).fit(X_fit, y_fit).predict_proba(X_val)[:, 1]
    grid = np.linspace(0.05, 0.95, 91)
    return grid[np.argmax([f1_score(y_val, proba >= t, average="macro") for t in grid])]


def clf_scores(pipe, X_tr, y_tr, X_te, y_te):
    threshold = tune_threshold(pipe, X_tr, y_tr)
    proba = clone(pipe).fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
    return {"PR_AUC": average_precision_score(y_te, proba), "ROC_AUC": roc_auc_score(y_te, proba),
            "F1_macro": f1_score(y_te, proba >= threshold, average="macro"), "threshold": threshold}


def reg_scores(pipe, X_tr, ylog_tr, X_te, y_te_hours):
    pred_log = clone(pipe).fit(X_tr, ylog_tr).predict(X_te)
    pred_h = np.expm1(pred_log)
    return {"MAE_hours": mean_absolute_error(y_te_hours, pred_h),
            "RMSE_hours": root_mean_squared_error(y_te_hours, pred_h),
            "MAE_log": mean_absolute_error(np.log1p(y_te_hours), pred_log)}


def tune_mlp(task, X_tr, y_tr):
    """Hyperparameters of the MLP, chosen with chronological cross-validation."""
    scoring = "average_precision" if task == "clf" else "neg_mean_absolute_error"
    search = GridSearchCV(mlp_pipeline(task, seed=0), MLP_GRID, scoring=scoring,
                          cv=TimeSeriesSplit(n_splits=3), n_jobs=-1, refit=False)
    search.fit(X_tr, y_tr)
    print(f"[{task}] best MLP params: {search.best_params_} (CV score {search.best_score_:.4f})")
    return search.best_params_


# ---------------------------------------------------------------- main
def run():
    X_tr, X_te, yc_tr, yc_te, ylog_tr, yr_te = load_split()
    print(f"Train: {len(X_tr):,} tickets | Test: {len(X_te):,} tickets\n")

    rows = []
    for task in ["clf", "reg"]:
        y_tr = yc_tr if task == "clf" else ylog_tr
        best = tune_mlp(task, X_tr, y_tr)
        for seed in SEEDS:
            candidates = {
                "MLP": mlp_pipeline(task, seed).set_params(**best),
                "LightGBM": clone(clf_pipelines["LightGBM"] if task == "clf" else reg_pipelines["LightGBM"])
                .set_params(model__random_state=seed, model__verbose=-1),
            }
            for name, pipe in candidates.items():
                scores = (clf_scores(pipe, X_tr, yc_tr, X_te, yc_te) if task == "clf"
                          else reg_scores(pipe, X_tr, ylog_tr, X_te, yr_te))
                rows.append({"task": task, "model": name, "seed": seed, **scores})
            print(f"[{task}] seed {seed} done")

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(project_root, "results_mlp_vs_lightgbm.csv"), index=False)
    for task, cols in [("clf", ["PR_AUC", "ROC_AUC", "F1_macro"]), ("reg", ["MAE_hours", "RMSE_hours", "MAE_log"])]:
        summary = res[res.task == task].groupby("model")[cols].agg(["mean", "std"])
        print(f"\n===== {task.upper()} (mean and std over {len(SEEDS)} seeds) =====")
        print(summary.round(4).to_string())


if __name__ == "__main__":
    run()


"""
RESULTS (official split, 48,160 train / 10,009 test tickets, 5 seeds)

Best MLP params (TimeSeriesSplit): clf alpha=1e-3, (64, 32) | reg alpha=1e-2, (128, 64)

===== CLF (mean and std over 5 seeds) =====
          PR_AUC         ROC_AUC         F1_macro
            mean     std    mean     std     mean     std
LightGBM  0.3951  0.0000  0.7024  0.0000   0.6088  0.0000
MLP       0.3579  0.0063  0.6674  0.0035   0.5652  0.0143

===== REG (mean and std over 5 seeds) =====
         MAE_hours         RMSE_hours          MAE_log
              mean     std       mean      std    mean     std
LightGBM   77.4739  0.0000   201.0448   0.0000  1.3225  0.0000
MLP        89.9785  4.1496   234.2736  13.6958  1.4118  0.0143

-> The MLP is below LightGBM on every metric, for both tasks, and less stable across seeds
   (consistent with Grinsztajn et al., 2022: tree-based models outperform deep learning
   on medium-sized tabular data).
-> Side finding: tuning the decision threshold raises LightGBM's F1 macro from 0.575
   (default threshold 0.5) to 0.609, without changing the model.
"""
