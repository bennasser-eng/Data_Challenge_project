"""
All models used in our benchmark
* Some of them exist in sklearn, others no
"""

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.svm import SVC, SVR
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.dummy import DummyClassifier, DummyRegressor

import lightgbm as lgb

from xgboost import XGBRegressor
from xgboost.sklearn import XGBClassifier

from src.transformers import HistoriqueSubID


CLASS_WEIGHT = {0:0.23, 1:0.77}

# pipeline  for classification 
clf_pipelines = {

    "DummyClassifier": Pipeline([
        ('model', DummyClassifier(random_state=42))]
    ),

    # Need StandardScaler
    "LogisticRegression": Pipeline([
        ('historic', HistoriqueSubID()),       
        ('scaler', StandardScaler()), 
        ('model', LogisticRegression(random_state=42, class_weight= CLASS_WEIGHT, max_iter=1000))
    ]),
    
    # Need StandardScaler
    "SVC": Pipeline([
        ('historic', HistoriqueSubID()),       
        ('scaler', StandardScaler()), 
        ('model', SVC(random_state=42, class_weight= CLASS_WEIGHT))
    ]),
    
    # No need for StandardScaler
    "RandomForestClassifier": Pipeline([
        ('historic', HistoriqueSubID()),       
        ('model', RandomForestClassifier(random_state=42, max_features= 'sqrt', criterion= 'gini', class_weight= CLASS_WEIGHT, n_jobs=-1))
    ]),

    # No need for StandardScaler
    "LightGBM": Pipeline([
        ('historic', HistoriqueSubID()),
        ('model', lgb.LGBMClassifier(random_state=42, class_weight= CLASS_WEIGHT, n_jobs=1))
    ]),

    "XGBClassifier":Pipeline([
        ('historic', HistoriqueSubID()),
        ('model',XGBClassifier(nthread=4,scale_pos_weight=3.35,seed=27))
])
 
    # Naive bayes , KNN, Decision tree , XGBoost, Ensemble...
}



reg_pipelines = {
    "DummyRegressor": Pipeline([
        ('model', DummyRegressor(constant= 0))
    ]),

    # Need StandardScaler
    "Ridge": Pipeline([
        ('historic', HistoriqueSubID()),
        ('scaler', StandardScaler()), 
        ('model', Ridge(random_state=42, max_iter=1000))
    ]),
    
    # Need StandardScaler    
    "SVR": Pipeline([
        ('historic', HistoriqueSubID()),
        ('scaler', StandardScaler()), 
        ('model', SVR())
    ]),
    
    # No need for StandardScaler
    "RandomForestRegressor": Pipeline([
        ('historic', HistoriqueSubID()),
        ('model', RandomForestRegressor(random_state=42, max_features= 'sqrt', n_jobs=1))
    ]),
    
    # No need for StandardScaler
    "LightGBM": Pipeline([
        ('historic', HistoriqueSubID()),
        ('model', lgb.LGBMRegressor(random_state=42, verbose=-1, n_jobs=1))
    ]),

    "XGBRegressor":Pipeline([
        ('historic', HistoriqueSubID()),
        ('model', XGBRegressor(random_state=42))
    ])
    

    # Naive bayes , KNN, Decision tree , XGBoost, Ensemble...
}



# hyperparamètres
clf_param_grids = {
    
    "DummyClassifier": {
        'model__strategy': ['prior', 'most_frequent', 'stratified', 'uniform', 'constant'],
        'model__constant': [0, 1],
    },

    "LogisticRegression": {
        'model__C': [0.01, 0.1, 1.0, 10.0], 
        'model__tol': [1e-4, 1e-3]
    },


    "SVC": [
    {
        'model__C': [0.01, 0.1, 1.0, 10.0],
        'model__kernel': ['rbf'], 
        'model__gamma': ['scale', 'auto']
    },
    {
        'model__C': [0.01, 0.1, 1.0, 10.0], 
        'model__kernel': ['poly'], 
        'model__gamma': ['scale', 'auto'], 
        'model__degree': [2, 3]
    },
    {
        'model__C': [0.01, 0.1, 1.0, 10.0], 
        'model__kernel': ['linear']
    },
],
    
    "RandomForestClassifier": {
        'model__n_estimators': [50, 100], 
        'model__max_depth': [5, 10, None], 
        'model__min_samples_split':[2, 5],
        'model__max_leaf_nodes': [10, None]
    },

    "LightGBM": {
        'model__n_estimators': [100, 300], 
        'model__learning_rate': [0.03, 0.1], 
        'model__num_leaves':[10, 50, 100]
    },

    "XGBClassifier":{
        'model__learning_rate': [0.1],
        'model__n_estimators':[1000],
        'model__max_depth':[5],
        'model__min_child_weight':[1],
        'model__gamma':[0],
        'model__subsample':[0.8],
        'model__colsample_bytree':[0.8],
        'model__objective':['binary:logistic']
    }
}





reg_param_grids = {
    
    "DummyRegressor": {
        'model__strategy': ['mean', 'median', 'constant'],
    },

    
    "SVR": [
        {
            'model__C': [0.01, 0.1, 1.0, 10.0],
            'model__kernel': ['rbf'], 
            'model__gamma': ['scale', 'auto']
        },
        {
            'model__C': [0.01, 0.1, 1.0, 10.0], 
            'model__kernel': ['poly'], 
            'model__gamma': ['scale', 'auto'], 
            'model__degree': [2, 3]
        },
        {
            'model__C': [0.01, 0.1, 1.0, 10.0], 
            'model__kernel': ['linear']
        },
    ],
    

    "RandomForestRegressor": {
        'model__n_estimators': [50, 100], 
        'model__max_depth': [5, 10, None], 
        'model__min_samples_split':[2, 5], 
        'model__max_leaf_nodes': [10, None]
    },

    "Ridge": {
        'model__alpha':[0.001, 0.1, 1.0, 10.0], 
        'model__max_iter':[100, 1000]
    },

    "LightGBM": {
        'model__n_estimators': [100, 300], 
        'model__learning_rate': [0.03, 0.1], 
        'model__num_leaves':[10, 50, 100]
    },

    "XGBRegressor":{
        'model__n_estimators':[100],
        'model__learning_rate':[0.1], 
        'model__max_depth':[6]
    }
    
}