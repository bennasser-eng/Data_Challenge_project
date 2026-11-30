"""Boruta feature selection for the regression target (log of the resolution time).

Run with `uv run --extra boruta python -m src.boruta_feature_selection`.
"""

import numpy as np
import pandas as pd
from boruta import BorutaPy
from sklearn.ensemble import RandomForestRegressor

from src.benchmark import DATA_PATH, TEST_SIZE
from src.models import FEATURE_COLUMNS
from src.training_utils import completion_times, temporal_split

# Columns known when a ticket is opened. SUBMIT_DATE_UT is only used by the requester history.
FEATURES = [column for column in FEATURE_COLUMNS if column != "SUBMIT_DATE_UT"]
FREQUENCY_ENCODED = ["SUBMITTED_BY_ID"]


def main() -> pd.DataFrame:
    data = pd.read_csv(DATA_PATH)

    # Select features on the benchmark's training tickets only, so the test period stays unseen.
    train_rows, _ = temporal_split(*completion_times(data), test_size=TEST_SIZE)
    data = data.iloc[train_rows]
    data = data[data["target_reg"] > 0]

    # Encoding by frequency of the requester ID; missing IDs get 0.
    X = data[FEATURES].copy()
    for column in FREQUENCY_ENCODED:
        X[column] = X[column].map(X[column].value_counts(normalize=True)).fillna(0)

    # Transformation on log1p to neutralize outliers
    y = np.log1p(data["target_reg"].to_numpy())

    # Execution of Boruta with a limited max_depth
    rf = RandomForestRegressor(n_jobs=-1, max_depth=7, n_estimators=100, random_state=42)
    boruta_selector = BorutaPy(rf, n_estimators="auto", verbose=1, random_state=42, max_iter=50)
    boruta_selector.fit(X.to_numpy(), y)

    results = pd.DataFrame(
        {
            "Attribut": FEATURES,
            "Boruta_Rank": boruta_selector.ranking_,
            "Keep": boruta_selector.support_,
        }
    ).sort_values("Boruta_Rank")
    print(results.to_string(index=False))
    return results


if __name__ == "__main__":
    main()
