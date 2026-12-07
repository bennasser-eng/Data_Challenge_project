"""
Script of benchmark classification.
"""

import sys
import os
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit, train_test_split

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.append(project_root)

from src.training_utils import tune_models, retrain_best_models, evaluate_models
from src.models import clf_pipelines, clf_param_grids

# Metrics
clf_metrics = {
"F1": lambda y_true, y_pred: f1_score(y_true, y_pred, average="macro"),
"Precision": lambda y_true, y_pred: precision_score(y_true, y_pred, average="macro", zero_division=0),
"Recall": lambda y_true, y_pred: recall_score(y_true, y_pred, average="macro", zero_division=0),
"ROC_AUC": lambda y_true, y_score: roc_auc_score(y_true, y_score, average="macro")
}


def run_benchmark(X_train, y_train, X_test, y_test):

    # --- Temporal Separation ---
    tscv = TimeSeriesSplit(n_splits=3)
    
    # --- SVC à part : tuning sur sous-échantillon chronologique (training so slow)
    svc_models = {"SVC": clf_pipelines["SVC"]}
    svc_grids = {"SVC": clf_param_grids["SVC"]}
    other_models = {k: v for k, v in clf_pipelines.items() if k != "SVC"}
    other_grids = {k: v for k, v in clf_param_grids.items() if k != "SVC"}
    
    # 12 000 dernières lignes du train (après censure), ordre chrono gardé
    X_sub = X_train.tail(12000)
    y_sub = y_train.tail(12000)
    
    print("\n=== Phase 1a : TUNING autres modèles (train complet) ===")
    optimal_configs = tune_models(
        X_train, y_train,
        models_dict=other_models,
        param_grids=other_grids,
        cv_strategy=tscv,
        scoring_metric='f1_macro'
        )
    print("\n=== Phase 1b : TUNING SVC (sous-échantillon 12 000 lignes) ===")
    svc_configs = tune_models(
        X_sub, y_sub,
        models_dict=svc_models,
        param_grids=svc_grids,
        cv_strategy=tscv,
        scoring_metric='f1_macro'
    )
    optimal_configs.update(svc_configs)


    print("\n=== Phase 2 : RETRAINING (on training data) ===")
    final_models = retrain_best_models(
        X_train, y_train, 
        models_dict=clf_pipelines, 
        best_configs=optimal_configs
    )

    print("\n=== Phase 3 : EVALUATION ===")
    results = evaluate_models(
        fitted_models=final_models, 
        X_train=X_train, y_train=y_train,
        X_test=X_test, y_test=y_test, 
        metrics_dict=clf_metrics
    )

    return results


if __name__ == "__main__":
    # Load data
    data_file = os.path.join(project_root, 'data', 'processed', 'cleaned_data.csv')
    data = pd.read_csv(data_file)
    
    X = data.drop(columns=['target_clf', 'target_reg', 'target_reg_log', 'nb_actions', 'LAST_DONE_BY_ID', 'SUBMITTED_BY_ID'])
    y = data['target_clf']
    y_reg = data['target_reg']
    
    X_train, X_test, y_train, y_test, y_reg_train, _ = train_test_split(X, y, y_reg, test_size=0.17, shuffle=False)
    
    cutoff = pd.to_datetime(X_test["SUBMIT_DATE_UT"]).min()
    end_train = pd.to_datetime(X_train["SUBMIT_DATE_UT"]) + pd.to_timedelta(y_reg_train, unit="h")
    mask = end_train <= cutoff
    X_train, y_train = X_train[mask], y_train[mask]
    
    X_train = X_train.drop(columns=["SUBMIT_DATE_UT"])
    X_test = X_test.drop(columns=["SUBMIT_DATE_UT"])

    # Executing the benchmark
    results = run_benchmark(X_train, y_train, X_test, y_test)
    
    # Performances
    print("\n PERFORMANCES:")
    colonnes = ['model_name', 'F1_train', 'F1_test', 'ROC_AUC_test', 'Precision_test', 'Recall_test']
    
    print(results[colonnes].sort_values(by='F1_test', ascending=False).to_string(index=False))