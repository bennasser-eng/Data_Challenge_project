"""AutoGluon baseline for the regression task (resolution time).

Run with `python -m src.auto_ml` (needs the `automl` extra).
"""

import numpy as np
import pandas as pd
from autogluon.tabular import TabularPredictor
from sklearn.metrics import mean_absolute_error

from src.benchmark import DATA_PATH, TEST_SIZE
from src.models import FEATURE_COLUMNS
from src.training_utils import completion_times, temporal_split

TIME_LIMIT = 600  # seconds of AutoGluon training

# Columns known when a ticket is opened. The submit date is left out: the test period
# comes after every training date, so the model could not learn from it.
FEATURES = [column for column in FEATURE_COLUMNS if column != "SUBMIT_DATE_UT"]
# Predicting log1p(hours) keeps the few very long tickets from dominating the loss.
LABEL = "target_reg_log"


def main() -> dict[str, float]:
    data = pd.read_csv(DATA_PATH)
    data = data[np.isfinite(data["target_reg"])].reset_index(drop=True)

    # Same split as the benchmarks: the latest 17% of tickets are the test set, and
    # training keeps only tickets already closed when the test period starts.
    submitted, completed = completion_times(data)
    train_rows, test_rows = temporal_split(submitted, completed, test_size=TEST_SIZE)

    columns = [*FEATURES, LABEL]
    train_data = data.iloc[train_rows][columns]
    test_data = data.iloc[test_rows][columns]

    predictor = TabularPredictor(
        label=LABEL, problem_type="regression", eval_metric="mean_absolute_error"
    ).fit(train_data=train_data, time_limit=TIME_LIMIT)

    # Evaluation of performance on test data. These scores are on the log scale.
    scores = predictor.evaluate(test_data)
    print("Scores de performance (temporel, log1p) :", scores)
    print(predictor.leaderboard(test_data))

    # Back to hours, to compare with MAE_test in results/regression.csv.
    hours = np.expm1(predictor.predict(test_data))
    scores["mae_hours"] = mean_absolute_error(data.iloc[test_rows]["target_reg"], hours)
    print(f"Test MAE in hours: {scores['mae_hours']:.1f}")
    return scores


if __name__ == "__main__":
    main()
