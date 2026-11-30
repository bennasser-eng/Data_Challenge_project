"""AutoGluon baseline for the regression task (resolution time in hours).

Run with `uv run --extra automl python -m src.auto_ml`.
"""

import numpy as np
import pandas as pd
from autogluon.tabular import TabularPredictor

from src.benchmark import DATA_PATH
from src.models import FEATURE_COLUMNS
from src.training_utils import completion_times, temporal_split

TEST_SIZE = 0.2  # the latest 20% of tickets are the test set
TIME_LIMIT = 120  # seconds of AutoGluon training


def main() -> dict[str, float]:
    data = pd.read_csv(DATA_PATH)
    data = data[np.isfinite(data["target_reg"])].reset_index(drop=True)

    # Train only on tickets already closed when the test period starts.
    submitted, completed = completion_times(data)
    train_rows, test_rows = temporal_split(submitted, completed, test_size=TEST_SIZE)

    # Only the columns known when a ticket is opened, plus the target.
    columns = [*FEATURE_COLUMNS, "target_reg"]
    train_data = data.iloc[train_rows][columns]
    test_data = data.iloc[test_rows][columns]

    # train AutoML for MSE
    predictor = TabularPredictor(
        label="target_reg", problem_type="regression", eval_metric="mean_squared_error"
    ).fit(train_data=train_data, time_limit=TIME_LIMIT)

    # Evaluation of performance on test data
    scores = predictor.evaluate(test_data)
    print("Scores de performance (temporel) :", scores)
    return scores


if __name__ == "__main__":
    main()
