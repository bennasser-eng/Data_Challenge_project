
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.metrics import average_precision_score, f1_score, mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit

FEATURES = [
    "SLA_DELAY", "allowed_time_log", "URGENCY_VALUE", "IMPACT_VALUE",
    "SD_CATALOG_PATH_EN", "REQUEST_ORIGIN", "submit_hour",
    "submit_dayofweek", "submit_month", "SUBMITTED_BY_ID"
]

CATEGORICAL = {"SD_CATALOG_PATH_EN", "REQUEST_ORIGIN", "SUBMITTED_BY_ID"}

SHORTLIST = [
    "SLA_DELAY", "allowed_time_log", "URGENCY_VALUE",
    "SD_CATALOG_PATH_EN", "REQUEST_ORIGIN",
    "submit_hour", "submit_dayofweek"
]


def load_data(path):
    data = pd.read_csv(path, sep=";", na_values=["NULL"], low_memory=False)

    for column in ["SUBMIT_DATE_UT", "END_DATE_UT", "MAX_RESOLUTION_DATE_UT"]:
        data[column] = pd.to_datetime(data[column], errors="coerce")

    data = data[data["SD_CATALOG_PATH_EN"].isin(["Incidents", "Service Request"])].copy()
    data = data.dropna(subset=["SUBMIT_DATE_UT", "END_DATE_UT", "MAX_RESOLUTION_DATE_UT"])

    data = data[
        (data["END_DATE_UT"] >= data["SUBMIT_DATE_UT"]) &
        (data["MAX_RESOLUTION_DATE_UT"] >= data["SUBMIT_DATE_UT"])
    ].copy()

    data["submit_hour"] = data["SUBMIT_DATE_UT"].dt.hour
    data["submit_dayofweek"] = data["SUBMIT_DATE_UT"].dt.dayofweek
    data["submit_month"] = data["SUBMIT_DATE_UT"].dt.month

    allowed = (
        data["MAX_RESOLUTION_DATE_UT"] - data["SUBMIT_DATE_UT"]
    ).dt.total_seconds() / 3600

    data["allowed_time_log"] = np.log1p(allowed.clip(lower=0, upper=8760))

    data["SUBMITTED_BY_ID"] = data["SUBMITTED_BY_ID"].map(
        lambda value: "__MISSING__" if pd.isna(value) else str(int(value))
    )

    data["REQUEST_ORIGIN"] = data["REQUEST_ORIGIN"].fillna("__MISSING__").astype(str)
    data["SD_CATALOG_PATH_EN"] = data["SD_CATALOG_PATH_EN"].astype(str)

    data["target_clf"] = (
        data["END_DATE_UT"] > data["MAX_RESOLUTION_DATE_UT"]
    ).astype("int8")

    data["target_reg"] = (
        data["END_DATE_UT"] - data["SUBMIT_DATE_UT"]
    ).dt.total_seconds() / 3600

    return data.sort_values(["SUBMIT_DATE_UT", "REQUEST_ID"]).reset_index(drop=True)


def matrices(train, validation, features):
    x_train = train[features].copy()
    x_validation = validation[features].copy()

    for column in CATEGORICAL.intersection(features):
        counts = x_train[column].value_counts()
        minimum = 5 if column == "SUBMITTED_BY_ID" else 1
        known = set(counts[counts >= minimum].index)
        categories = sorted(known | {"__OTHER__", "__MISSING__"})

        x_train[column] = pd.Categorical(
            x_train[column].where(x_train[column].isin(known), "__OTHER__").fillna("__MISSING__"),
            categories=categories
        )

        x_validation[column] = pd.Categorical(
            x_validation[column].where(x_validation[column].isin(known), "__OTHER__").fillna("__MISSING__"),
            categories=categories
        )

    return x_train, x_validation


def make_model(task):
    settings = dict(
        n_estimators=145,
        learning_rate=0.05,
        num_leaves=15,
        max_depth=-1,
        min_child_samples=110,
        reg_lambda=3.0,
        colsample_bytree=0.9,
        subsample=0.9,
        subsample_freq=1,
        random_state=42,
        n_jobs=3,
        verbosity=-1,
        max_bin=127
    )

    return LGBMClassifier(**settings) if task == "clf" else LGBMRegressor(**settings)


def predict(train, validation, features, task):
    x_train, x_validation = matrices(train, validation, features)
    model = make_model(task)

    if task == "clf":
        model.fit(x_train, train["target_clf"])
        return model.predict_proba(x_validation)[:, 1]

    model.fit(x_train, np.log1p(train["target_reg"]))
    return np.maximum(np.expm1(model.predict(x_validation)), 0)


def tune_thresholds(train, features):
    boundary = int(0.75 * len(train))
    cutoff = train.iloc[boundary]["SUBMIT_DATE_UT"]

    earlier = train.iloc[:boundary]
    earlier = earlier[earlier["END_DATE_UT"] <= cutoff]
    later = train.iloc[boundary:]

    probabilities = predict(earlier, later, features, "clf")
    y = later["target_clf"].to_numpy()
    thresholds = np.linspace(0.05, 0.85, 161)

    results = []

    for average in ["binary", "macro"]:
        scores = np.array([
            f1_score(y, probabilities >= threshold, average=average, zero_division=0)
            for threshold in thresholds
        ])

        best = np.flatnonzero(np.isclose(scores, scores.max()))
        results.append(float(thresholds[best[len(best) // 2]]))

    return results


def evaluate(train, validation, features):
    threshold_positive, threshold_macro = tune_thresholds(train, features)

    probabilities = predict(train, validation, features, "clf")
    y_clf = validation["target_clf"].to_numpy()

    predictions = predict(train, validation, features, "reg")

    return {
        "PR_AUC": average_precision_score(y_clf, probabilities),
        "F1_violation": f1_score(
            y_clf, probabilities >= threshold_positive, zero_division=0
        ),
        "F1_macro": f1_score(
            y_clf, probabilities >= threshold_macro,
            average="macro", zero_division=0
        ),
        "MAE_hours": mean_absolute_error(validation["target_reg"], predictions)
    }


def run(data, output):
    output.mkdir(parents=True, exist_ok=True)

    split_at = int(0.8 * len(data))
    folds = TimeSeriesSplit(n_splits=3).split(np.arange(split_at))
    results = []

    print(
        f"Labeled tickets: {len(data)} | Final holdout: {len(data) - split_at}",
        flush=True
    )

    for fold_number, (training_indices, validation_indices) in enumerate(folds, 1):
        cutoff = data.iloc[validation_indices[0]]["SUBMIT_DATE_UT"]

        train = data.iloc[training_indices]
        train = train[train["END_DATE_UT"] <= cutoff].copy()
        validation = data.iloc[validation_indices].copy()

        print(
            f"Fold {fold_number}: train={len(train)} validation={len(validation)}",
            flush=True
        )

        baseline = evaluate(train, validation, FEATURES)

        for feature in FEATURES:
            reduced = evaluate(
                train, validation,
                [name for name in FEATURES if name != feature]
            )

            row = {
                "fold": fold_number,
                "feature": feature,
                "PR_AUC_delta": baseline["PR_AUC"] - reduced["PR_AUC"],
                "F1_violation_delta": baseline["F1_violation"] - reduced["F1_violation"],
                "F1_macro_delta": baseline["F1_macro"] - reduced["F1_macro"],
                "MAE_benefit_hours": reduced["MAE_hours"] - baseline["MAE_hours"]
            }

            results.append(row)

            print(
                f"  {feature:23s} "
                f"PR-AUC={row['PR_AUC_delta']:+.4f} "
                f"F1+={row['F1_violation_delta']:+.4f} "
                f"Macro-F1={row['F1_macro_delta']:+.4f} "
                f"MAE benefit={row['MAE_benefit_hours']:+.2f}h",
                flush=True
            )

    per_fold = pd.DataFrame(results)
    per_fold.to_csv(output / "ablation_each_fold.csv", index=False)

    summary = per_fold.groupby("feature", as_index=False)[
        ["PR_AUC_delta", "F1_violation_delta", "F1_macro_delta", "MAE_benefit_hours"]
    ].mean()

    for column in ["PR_AUC_delta", "F1_violation_delta", "F1_macro_delta"]:
        summary[column + "_positive_folds"] = (
            per_fold.groupby("feature")[column]
            .apply(lambda values: int((values > 0).sum()))
            .reindex(summary["feature"])
            .to_numpy()
        )

    summary = summary.sort_values("PR_AUC_delta", ascending=False)
    summary.to_csv(output / "ablation_summary.csv", index=False)

    print("\nAVERAGE ABLATION RESULTS", flush=True)
    print(
        summary.to_string(
            index=False,
            float_format=lambda value: f"{value:+.4f}"
        ),
        flush=True
    )

    cutoff = data.iloc[split_at]["SUBMIT_DATE_UT"]
    train = data.iloc[:split_at]
    train = train[train["END_DATE_UT"] <= cutoff].copy()
    validation = data.iloc[split_at:].copy()

    holdout = []

    for name, features in [
        ("without_ID", SHORTLIST),
        ("with_ID", SHORTLIST + ["SUBMITTED_BY_ID"])
    ]:
        scores = evaluate(train, validation, features)
        holdout.append({"feature_set": name, **scores})

    holdout = pd.DataFrame(holdout)
    holdout.to_csv(output / "final_holdout.csv", index=False)

    print("\nFINAL HOLDOUT", flush=True)
    print(
        holdout.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}"
        ),
        flush=True
    )

    improvement = (
        holdout.loc[holdout.feature_set == "with_ID", "MAE_hours"].iloc[0]
        - holdout.loc[holdout.feature_set == "without_ID", "MAE_hours"].iloc[0]
    )

    print(f"\nMAE reduction when ID is removed: {improvement:.4f} hours")
    print(f"\nResults saved to: {output.resolve()}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=None)
    parser.add_argument("--output", default="feature_selection_results")
    args = parser.parse_args()

    if args.csv:
        csv = Path(args.csv)
    else:
        roots = [
            Path.cwd(),
            Path.cwd().parent,
            Path(__file__).resolve().parent,
            Path(__file__).resolve().parent.parent
        ]

        candidates = []
        for root in roots:
            candidates.extend(root.rglob("raw_EV_data_challenge.csv"))

        if not candidates:
            parser.error(
                "Could not find raw_EV_data_challenge.csv. "
                "Run with --csv PATH_TO_RAW_CSV"
            )

        csv = candidates[0]

    if not csv.is_file():
        parser.error(f"CSV not found: {csv}")

    run(load_data(csv), Path(args.output))


if __name__ == "__main__":
    main()
