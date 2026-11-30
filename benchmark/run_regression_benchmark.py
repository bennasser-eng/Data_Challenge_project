"""
Script of benchmark regression.
"""

import sys
import os
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import TimeSeriesSplit, train_test_split

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.append(project_root)

from src.training_utils import tune_models, retrain_best_models, evaluate_models
from src.models import reg_pipelines, reg_param_grids


# Metrics
reg_metrics = {
"MAE": lambda y_true, y_pred: mean_absolute_error(y_true, y_pred, multioutput='uniform_average'),
"RMSE": lambda y_true, y_pred: root_mean_squared_error(y_true, y_pred, multioutput='uniform_average')
}


def run_benchmark(X_train, y_train, X_test, y_test):

    # Temporal Separation
    tscv = TimeSeriesSplit(n_splits=3)

    # Executing the pipeline
    print("\n=== Phase 1 : TUNING (Cross Validation) ===")
    optimal_configs = tune_models(
        X_train, y_train, 
        models_dict=reg_pipelines, 
        param_grids=reg_param_grids, 
        cv_strategy=tscv, 
        scoring_metric='neg_mean_absolute_error'
    )

    print("\n=== Phase 2 : RETRAINING (on training data) ===")
    final_models = retrain_best_models(
        X_train, y_train, 
        models_dict=reg_pipelines, 
        best_configs=optimal_configs
    )

    print("\n=== Phase 3 : EVALUATION ===")
    results = evaluate_models(fitted_models=final_models, 
        X_train=X_train, y_train=y_train,
        X_test=X_test, y_test=y_test, 
        metrics_dict=reg_metrics
    )

    return results


if __name__ == "__main__":
    # Load data
    data_file = os.path.join(project_root, 'data', 'processed', 'cleaned_data.csv')
    data = pd.read_csv(data_file)

    X = data.drop(columns=['target_clf', 'target_reg', 'target_reg_log', 'nb_actions', 'LAST_DONE_BY_ID'])
    y = np.log1p(data['target_reg'])
    y_raw = data['target_reg']
    
    X_train, X_test, y_train, y_test, y_raw_train, _ = train_test_split(X, y, y_raw, test_size=0.17, shuffle=False)
    
    cutoff = pd.to_datetime(X_test["SUBMIT_DATE_UT"]).min()
    end_train = pd.to_datetime(X_train["SUBMIT_DATE_UT"]) + pd.to_timedelta(y_raw_train, unit="h")
    mask = end_train <= cutoff
    X_train, y_train = X_train[mask], y_train[mask]
    
    X_train = X_train.drop(columns=["SUBMIT_DATE_UT"])
    X_test = X_test.drop(columns=["SUBMIT_DATE_UT"])
        
    # Executing the benchmark
    results = run_benchmark(X_train, y_train, X_test, y_test)
    
    # Performances
    print("\n PERFORMANCES:")
    colonnes = ['model_name', 'MAE_train', 'MAE_test', 'RMSE_train', 'RMSE_test']
    
    print(results[colonnes].sort_values(by='MAE_test', ascending=True).to_string(index=False))