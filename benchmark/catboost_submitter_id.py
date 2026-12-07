"""
Should SUBMITTED_BY_ID be kept? CatBoost vs LightGBM, with and without the requester ID.

CatBoost (Prokhorenkova et al., 2018) encodes a categorical feature with *ordered target
statistics*: each training ticket only uses the targets of tickets placed before it in a
random permutation, so the encoding does not leak its own target. The team's LightGBM uses
src/transformers.HistoriqueSubID, a "greedy" target statistic (computed on the whole
training set, the ticket's own target included).

Four arms, for both tasks:
- LightGBM + ID  : team pipeline (HistoriqueSubID + LightGBM)
- LightGBM - ID  : same LightGBM, SUBMITTED_BY_ID dropped
- CatBoost + ID  : SUBMITTED_BY_ID passed as a categorical feature (ordered TS)
- CatBoost - ID  : SUBMITTED_BY_ID dropped

Setup identical to the team benchmarks (cleaned_data.csv, nb_actions and LAST_DONE_BY_ID
excluded, training tickets ending after the test cutoff removed), evaluated on the official
split (last 17%) and 3 consecutive test windows. Default hyperparameters for both libraries.
Classification: class weights for both models, F1 threshold tuned on the last 15% of the
training period. Regression: log1p target.

Run from the repository root:
    python benchmark/catboost_submitter_id.py
"""

import os
import sys
import time

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.base import clone
from sklearn.metrics import average_precision_score, f1_score, mean_absolute_error, roc_auc_score

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.append(project_root)

from src.models import clf_pipelines, reg_pipelines

DROP = ["target_clf", "target_reg", "target_reg_log", "nb_actions", "LAST_DONE_BY_ID", "SUBMIT_DATE_UT"]
ID = "SUBMITTED_BY_ID"
SPLITS = {  # (test start, test end) as fractions of the data sorted by opening date
    "official (83-100%)": (0.83, 1.00),
    "window 1 (55-70%)": (0.55, 0.70),
    "window 2 (70-85%)": (0.70, 0.85),
    "window 3 (85-100%)": (0.85, 1.00),
}


# ---------------------------------------------------------------- data
def load():
    data = pd.read_csv(os.path.join(project_root, "data", "processed", "cleaned_data.csv"))
    feats = [c for c in data.columns if c not in DROP]
    return data, feats


def make_split(data, start, end):
    n = len(data)
    tr, te = data.iloc[:int(n * start)], data.iloc[int(n * start):int(n * end)]
    cutoff = pd.to_datetime(te["SUBMIT_DATE_UT"]).min()
    end_train = pd.to_datetime(tr["SUBMIT_DATE_UT"]) + pd.to_timedelta(tr["target_reg"], unit="h")
    return tr[end_train <= cutoff], te


# ---------------------------------------------------------------- models
class CatBoostWithID:
    """CatBoost with SUBMITTED_BY_ID as a categorical feature (unknown/missing -> 'missing')."""

    def __init__(self, task, use_id, seed=0):
        self.task, self.use_id = task, use_id
        params = dict(random_seed=seed, verbose=0, thread_count=-1, allow_writing_files=False)
        self.model = (CatBoostClassifier(auto_class_weights="Balanced", **params) if task == "clf"
                      else CatBoostRegressor(loss_function="RMSE", **params))

    def _prep(self, X):
        X = X.copy()
        if self.use_id:
            X[ID] = X[ID].fillna(-1).astype(int).astype(str)
        else:
            X = X.drop(columns=ID)
        return X

    def fit(self, X, y):
        cat = [ID] if self.use_id else []
        self.model.fit(self._prep(X), y, cat_features=cat)
        return self

    def predict(self, X):
        return self.model.predict(self._prep(X))

    def predict_proba(self, X):
        return self.model.predict_proba(self._prep(X))


def lightgbm(task, use_id):
    pipe = clone((clf_pipelines if task == "clf" else reg_pipelines)["LightGBM"])
    pipe.set_params(model__verbose=-1)
    if use_id:
        return pipe
    return clone(pipe["model"])  # same LightGBM, no requester-history step


class DropID:
    """Wrap an estimator so that SUBMITTED_BY_ID is removed before fit/predict."""

    def __init__(self, est):
        self.est = est

    def fit(self, X, y):
        self.est.fit(X.drop(columns=ID), y)
        return self

    def predict(self, X):
        return self.est.predict(X.drop(columns=ID))

    def predict_proba(self, X):
        return self.est.predict_proba(X.drop(columns=ID))


def build(arm, task):
    lib, use_id = arm.split(" ")[0], arm.endswith("+ ID")
    if lib == "CatBoost":
        return CatBoostWithID(task, use_id)
    est = lightgbm(task, use_id)
    return est if use_id else DropID(est)


ARMS = ["LightGBM + ID", "LightGBM - ID", "CatBoost + ID", "CatBoost - ID"]


# ---------------------------------------------------------------- evaluation
def tuned_threshold(arm, X, y):
    """F1-macro-optimal threshold learned on the last 15% of the training period."""
    cut = int(len(X) * 0.85)
    proba = build(arm, "clf").fit(X.iloc[:cut], y.iloc[:cut]).predict_proba(X.iloc[cut:])[:, 1]
    grid = np.linspace(0.05, 0.95, 91)
    return grid[np.argmax([f1_score(y.iloc[cut:], proba >= t, average="macro") for t in grid])]


def run():
    data, feats = load()
    print(f"{len(data):,} tickets | features: {feats}\n")
    rows = []
    for split_name, (start, end) in SPLITS.items():
        tr, te = make_split(data, start, end)
        for task in ["clf", "reg"]:
            for arm in ARMS:
                t0 = time.time()
                X_tr, X_te = tr[feats], te[feats]
                if task == "clf":
                    y_tr, y_te = tr["target_clf"], te["target_clf"]
                    thr = tuned_threshold(arm, X_tr, y_tr)
                    proba = build(arm, task).fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
                    scores = {"PR_AUC": average_precision_score(y_te, proba),
                              "ROC_AUC": roc_auc_score(y_te, proba),
                              "F1_macro": f1_score(y_te, proba >= thr, average="macro")}
                else:
                    pred_log = build(arm, task).fit(X_tr, np.log1p(tr["target_reg"])).predict(X_te)
                    scores = {"MAE_hours": mean_absolute_error(te["target_reg"], np.expm1(pred_log)),
                              "MAE_log": mean_absolute_error(np.log1p(te["target_reg"]), pred_log)}
                rows.append({"split": split_name, "task": task, "arm": arm, **scores})
                print(f"[{split_name}] {task} {arm}: "
                      + ", ".join(f"{k}={v:.3f}" for k, v in scores.items()) + f"  ({time.time() - t0:.0f}s)")

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(project_root, "results_catboost_submitter_id.csv"), index=False)
    pd.set_option("display.width", 220)
    for task, metrics in [("clf", ["PR_AUC", "ROC_AUC", "F1_macro"]), ("reg", ["MAE_hours", "MAE_log"])]:
        for m in metrics:
            p = res[res.task == task].pivot(index="arm", columns="split", values=m).loc[ARMS]
            p["mean"] = p.mean(axis=1)
            print(f"\n===== {task.upper()} - {m} =====")
            print(p.round(3).to_string())


if __name__ == "__main__":
    run()


"""
RESULTS (default hyperparameters, 1 seed)

===== CLF - PR_AUC =====
               official  window 1  window 2  window 3   mean
LightGBM + ID     0.395     0.461     0.629     0.391  0.469
LightGBM - ID     0.393     0.491     0.630     0.403  0.479
CatBoost + ID     0.407     0.504     0.637     0.411  0.490
CatBoost - ID     0.403     0.488     0.629     0.410  0.483

===== CLF - ROC_AUC =====
LightGBM + ID     0.702     0.727     0.774     0.699  0.726
LightGBM - ID     0.697     0.743     0.769     0.703  0.728
CatBoost + ID     0.712     0.752     0.783     0.714  0.740
CatBoost - ID     0.700     0.740     0.769     0.704  0.728

===== REG - MAE_log =====
LightGBM + ID     1.323     1.443     1.354     1.314  1.358
LightGBM - ID     1.309     1.454     1.358     1.301  1.356
CatBoost + ID     1.285     1.414     1.316     1.278  1.324
CatBoost - ID     1.303     1.439     1.342     1.293  1.344

===== REG - MAE_hours =====
LightGBM + ID    77.474   149.420   122.220    72.455  105.392
LightGBM - ID    75.513   146.285   119.789    71.055  103.161
CatBoost + ID    76.787   147.649   122.032    71.724  104.548
CatBoost - ID    76.190   147.401   121.572    71.450  104.153

-> Classification: CatBoost + ID is the best setup on all 4 splits (PR-AUC and ROC-AUC).
   With CatBoost's ordered encoding the requester ID helps (4/4 splits); with the greedy
   HistoriqueSubID + LightGBM it does not (PR-AUC lower with the ID on 3/4 splits).
-> Regression: CatBoost + ID is the best on MAE in log scale (the team benchmark metric) on
   all 4 splits; on MAE in hours, LightGBM without the ID is marginally better (~1 h).
-> Decision: keep SUBMITTED_BY_ID, encoded by CatBoost.
"""
