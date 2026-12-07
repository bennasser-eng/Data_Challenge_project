"""
All models used in our benchmark
* Some of them exist in sklearn, others no
"""

import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, FunctionTransformer, OneHotEncoder
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.svm import SVC, SVR
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.dummy import DummyClassifier, DummyRegressor

import lightgbm as lgb

from xgboost import XGBRegressor
from xgboost.sklearn import XGBClassifier

from catboost import CatBoostClassifier, CatBoostRegressor

from src.transformers import HistoriqueSubID, SubmitterIDAsCategory


CLASS_WEIGHT = {0:0.23, 1:0.77}


def mlp_preprocessing(history_cols):
    """
    Preparation des entrees pour un reseau de neurones (apres HistoriqueSubID) :
    log des durees tres asymetriques, one-hot pour l'urgence / le jour / l'heure,
    mise a l'echelle de toutes les colonnes.
    """
    log_scale = Pipeline([('log', FunctionTransformer(np.log1p)), ('scale', StandardScaler())])
    return ColumnTransformer([
        ('log', log_scale, ['allowed_time', 'SLA_DELAY']),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False),
         ['URGENCY_VALUE', 'submit_dayofweek', 'submit_hour']),
        ('history', StandardScaler(), history_cols),
    ], remainder=StandardScaler())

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
]),

    # SUBMITTED_BY_ID encode par CatBoost (ordered target statistics), pas de HistoriqueSubID.
    # cat_features en tuple : une liste empeche sklearn de cloner le modele (GridSearchCV)
    "CatBoostClassifier": Pipeline([
        ('id_as_category', SubmitterIDAsCategory()),
        ('model', CatBoostClassifier(cat_features=('SUBMITTED_BY_ID',), auto_class_weights='Balanced',
                                     random_seed=42, verbose=0, thread_count=1, allow_writing_files=False))
    ]),

    # Need preprocessing (log, one-hot, scaling). No class_weight in sklearn's MLP.
    # early_stopping=False : sklearn's early stopping uses a RANDOM validation split (mixes past and future)
    "MLPClassifier": Pipeline([
        ('historic', HistoriqueSubID()),
        ('prep', mlp_preprocessing(['submitter_viol_rate', 'submitter_known'])),
        ('model', MLPClassifier(hidden_layer_sizes=(64, 32), activation='relu', solver='adam',
                                batch_size=256, max_iter=60, early_stopping=False, random_state=42))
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
    ]),

    # SUBMITTED_BY_ID encode par CatBoost (ordered target statistics), pas de HistoriqueSubID.
    # cat_features en tuple : une liste empeche sklearn de cloner le modele (GridSearchCV)
    "CatBoostRegressor": Pipeline([
        ('id_as_category', SubmitterIDAsCategory()),
        ('model', CatBoostRegressor(cat_features=('SUBMITTED_BY_ID',), loss_function='RMSE',
                                    random_seed=42, verbose=0, thread_count=1, allow_writing_files=False))
    ]),

    # Need preprocessing (log, one-hot, scaling)
    "MLPRegressor": Pipeline([
        ('historic', HistoriqueSubID()),
        ('prep', mlp_preprocessing(['submitter_mean_dur', 'submitter_std_dur', 'submitter_known'])),
        ('model', MLPRegressor(hidden_layer_sizes=(128, 64), activation='relu', solver='adam',
                               batch_size=256, max_iter=60, early_stopping=False, random_state=42))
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
    },

    "CatBoostClassifier": {
        'model__iterations': [500, 1000],
        'model__learning_rate': [0.03, 0.1],
        'model__depth': [4, 6, 8]
    },

    "MLPClassifier": {
        'model__hidden_layer_sizes': [(64, 32), (128, 64)],
        'model__alpha': [1e-4, 1e-3, 1e-2]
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
    },

    "CatBoostRegressor": {
        'model__iterations': [500, 1000],
        'model__learning_rate': [0.03, 0.1],
        'model__depth': [4, 6, 8]
    },

    "MLPRegressor": {
        'model__hidden_layer_sizes': [(64, 32), (128, 64)],
        'model__alpha': [1e-4, 1e-3, 1e-2]
    }
}