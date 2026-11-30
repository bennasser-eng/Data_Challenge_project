"""
Transformers used on sklearn
"""

from typing import Self

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator, TransformerMixin


class HistoriqueSubID(BaseEstimator, TransformerMixin):
    """Requester history (SUBMITTED_BY_ID) as a sklearn transformer.

    fit() needs completed_at, the completion time of each training ticket.
    For each ticket, transform() only uses tickets from the same requester
    that were closed before it was submitted, so a ticket never sees its own
    outcome or outcomes from the future.
    Requesters outside the top_n most frequent, or without past tickets, get -1.
    """

    def __init__(self, top_n: int = 1000) -> None:
        self.top_n = top_n

    def fit(self, X: pd.DataFrame, y: ArrayLike, completed_at: ArrayLike | None = None) -> Self:
        if completed_at is None:
            raise ValueError(
                "HistoriqueSubID.fit needs completed_at (completion time of each ticket)."
            )

        y = np.asarray(y, dtype=float)
        # Binary 0/1 -> classification: violation rate.
        # Continuous -> regression: mean / std of the duration.
        self.mode_ = "clf" if set(np.unique(y[~np.isnan(y)])) <= {0, 1} else "reg"

        ids = X["SUBMITTED_BY_ID"]
        # Ties in ticket counts are broken by ID, so the top_n cut-off does not
        # depend on how the pandas version orders equal counts.
        counts = ids.value_counts().sort_index().sort_values(ascending=False, kind="stable")
        self.top_ids_ = pd.Index(counts.head(self.top_n).index)

        history = pd.DataFrame(
            {
                "id": self.top_ids_.get_indexer(ids),
                "completed": pd.to_datetime(np.asarray(completed_at)).astype("datetime64[ns]"),
                "y": y,
            }
        )
        history = history[history["id"] >= 0].dropna().sort_values("completed", kind="stable")

        # Running statistics per requester, in completion order.
        by_id = history.groupby("id")
        count = by_id.cumcount() + 1
        total = by_id["y"].cumsum()
        history["mean"] = total / count
        if self.mode_ == "reg":
            squares = (history["y"] ** 2).groupby(history["id"]).cumsum()
            variance = (squares - total * history["mean"]) / (count - 1).clip(lower=1)
            history["std"] = np.sqrt(variance.clip(lower=0))

        self.history_ = history.drop(columns="y")
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        queries = pd.DataFrame(
            {
                "id": self.top_ids_.get_indexer(X["SUBMITTED_BY_ID"]),
                "submitted": pd.to_datetime(X["SUBMIT_DATE_UT"])
                .to_numpy()
                .astype("datetime64[ns]"),
                "row": np.arange(len(X)),
            }
        )
        queries = queries[queries["id"] >= 0].sort_values("submitted", kind="stable")

        # Latest history entry closed strictly before each ticket was submitted.
        past = (
            pd.merge_asof(
                queries,
                self.history_,
                left_on="submitted",
                right_on="completed",
                by="id",
                allow_exact_matches=False,
            )
            .set_index("row")
            .reindex(np.arange(len(X)))
        )

        X = X.drop(columns=["SUBMITTED_BY_ID", "SUBMIT_DATE_UT"])
        if self.mode_ == "clf":
            X["submitter_viol_rate"] = past["mean"].fillna(-1.0).to_numpy()
        else:
            X["submitter_mean_dur"] = past["mean"].fillna(-1.0).to_numpy()
            X["submitter_std_dur"] = past["std"].fillna(-1.0).to_numpy()
        X["submitter_known"] = past["mean"].notna().astype(int).to_numpy()
        return X
