import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from autogluon.tabular import TabularPredictor

# Load data
df = pd.read_csv("../data/processed/cleaned_data.csv")
df["SUBMITTED_BY_ID"] = df["SUBMITTED_BY_ID"].astype("category")

DROP = ["target_clf", "target_reg","target_reg_log", "nb_actions", "LAST_DONE_BY_ID", "SUBMIT_DATE_UT"]

# 83 % train, 17 % test
train_data, test_data = train_test_split(df, test_size=0.17, shuffle=False)

cutoff = pd.to_datetime(test_data["SUBMIT_DATE_UT"]).min()
end_train = (
    pd.to_datetime(train_data["SUBMIT_DATE_UT"])
    + pd.to_timedelta(train_data["target_reg"], unit="h")
)
train_data = train_data[end_train <= cutoff].copy()

train_data = train_data.drop(columns=DROP)
test_data = test_data.drop(columns=DROP)

# Cible en log, métrique MAE
predictor = TabularPredictor(
    label="target_reg_log",
    problem_type="regression",
    eval_metric="mean_absolute_error",
).fit(train_data=train_data, time_limit=1200)

scores = predictor.evaluate(test_data)
print("Scores de performance (temporel) :", scores)
print(predictor.leaderboard(test_data, silent=True))