"""
Transformers used on sklearn
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin



"""
Historique du demandeur (SUBMITTED_BY_ID) comme transformer sklearn.
Calcule dans fit(), sur le train uniquement, puis applique en transform().
Les IDs inconnus ou hors top 1000 prennent -1.
"""
class HistoriqueSubID(BaseEstimator, TransformerMixin):
    def __init__(self, top_n=1000):
        self.top_n = top_n

    def fit(self, X, y):
        ids = X["SUBMITTED_BY_ID"]
        counts = ids.value_counts()
        self.top_ids_ = set(counts.head(self.top_n).index)
        y = pd.Series(np.asarray(y), index=X.index)
        
        # Binaire 0/1 -> classification : taux de violation.
        # Continu -> regression : moyenne / ecart-type de la duree.
        is_binary = set(np.unique(y.dropna())) <= {0, 1}
        mode = "clf" if is_binary else "reg"
        self.mode_ = mode
        
        if mode == "clf":
            viol = pd.DataFrame({"id": ids, "y": y}).groupby("id")["y"].mean()
            self.encoding_ = viol[viol.index.isin(self.top_ids_)].to_dict()
            self.dur_mean_ = {}
            self.dur_std_ = {}
        
        else:  # mode = reg
            dur = pd.DataFrame({"id": ids, "d": y}).groupby("id")["d"].agg(["mean", "std"])
            dur = dur[dur.index.isin(self.top_ids_)]
            self.dur_mean_ = dur["mean"].to_dict()
            self.dur_std_ = dur["std"].fillna(0).to_dict()
            self.encoding_ = {}
        return self

    
    def transform(self, X):
        X = X.copy()
        ids = X["SUBMITTED_BY_ID"]

        if self.mode_ == 'clf':
            X["submitter_viol_rate"] = ids.map(self.encoding_).fillna(-1.0)
            X["submitter_known"] = ids.isin(self.top_ids_).astype(int)
            
        if self.mode_ == 'reg':
            X["submitter_mean_dur"] = ids.map(self.dur_mean_).fillna(-1.0)
            X["submitter_std_dur"] = ids.map(self.dur_std_).fillna(-1.0)
            X["submitter_known"] = ids.isin(self.top_ids_).astype(int)
        
        return X.drop(columns=["SUBMITTED_BY_ID"])



"""
Identifiant du demandeur comme variable categorielle pour CatBoost.
CatBoost encode lui-meme SUBMITTED_BY_ID avec des "ordered target statistics"
(Prokhorenkova et al., 2018) : chaque ticket d'entrainement n'utilise que la cible
des tickets places avant lui, ce qui evite la fuite de sa propre cible.
Ce transformer convertit seulement l'ID en texte (ID manquant -> "-1").
"""
class SubmitterIDAsCategory(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        X["SUBMITTED_BY_ID"] = X["SUBMITTED_BY_ID"].fillna(-1).astype(int).astype(str)
        return X
