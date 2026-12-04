import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.metrics import average_precision_score, f1_score, mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit

ORIGIN_COLUMNS = [
    "Email",
    "Front_Office",
    "Phone",
    "Shopping_Cart",
    "Webservice_CS_Platform",
    "Webservice_ES_Platform",
    "Webservice_EvO_Platform",
]

FEATURE_GROUPS = {
    "SLA_DELAY": ["SLA_DELAY"],
    "allowed_time": ["allowed_time"],
    "URGENCY_VALUE": ["URGENCY_VALUE"],
    "IMPACT_VALUE": ["IMPACT_VALUE"],
    "SD_CATALOG_PATH_EN": ["is_incident"],
    "REQUEST_ORIGIN": ORIGIN_COLUMNS,
    "submit_hour": ["submit_hour"],
    "submit_dayofweek": ["submit_dayofweek"],
    "submit_month": ["submit_month"],
    "SUBMITTED_BY_ID": ["SUBMITTED_BY_ID"],
}

BASELINE_GROUPS = [
    "SLA_DELAY",
    "allowed_time",
    "URGENCY_VALUE",
    "SD_CATALOG_PATH_EN",
    "REQUEST_ORIGIN",
    "submit_hour",
    "submit_dayofweek",
]


def select_columns(groups):
    return [column for group in groups for column in FEATURE_GROUPS[group]]


def load_data(path):
    data = pd.read_csv(path, low_memory=False)
    required = {
        "SUBMIT_DATE_UT", "target_clf", "target_reg",
        *select_columns(FEATURE_GROUPS),
    } - {"submit_month"}
    missing = sorted(required - set(data.columns))
    if missing:
        raise ValueError(f"Missing columns in cleaned_data.csv: {missing}")

    data["SUBMIT_DATE_UT"] = pd.to_datetime(
        data["SUBMIT_DATE_UT"], errors="coerce", utc=True
    )
    data["target_clf"] = pd.to_numeric(data["target_clf"], errors="coerce")
    data["target_reg"] = pd.to_numeric(data["target_reg"], errors="coerce")

    data = data.loc[
        data["SUBMIT_DATE_UT"].notna()
        & data["target_clf"].isin([0, 1])
        & np.isfinite(data["target_reg"])
        & (data["target_reg"] >= 0)
    ].copy()

    data["submit_month"] = data["SUBMIT_DATE_UT"].dt.month
    data["SUBMITTED_BY_ID"] = (
        data["SUBMITTED_BY_ID"].astype("string")
        .fillna("__MISSING__")
        .str.replace(r"\.0$", "", regex=True)
    )

    for column in select_columns(FEATURE_GROUPS):
        if column != "SUBMITTED_BY_ID":
            data[column] = pd.to_numeric(data[column], errors="coerce")

    data["target_clf"] = data["target_clf"].astype("int8")
    data = data.sort_values("SUBMIT_DATE_UT", kind="stable").reset_index(drop=True)
    return data


def make_matrices(train, validation, groups):
    columns = select_columns(groups)
    x_train = train[columns].copy()
    x_validation = validation[columns].copy()

    if "SUBMITTED_BY_ID" in columns:
        counts = x_train["SUBMITTED_BY_ID"].value_counts()
        known_ids = set(counts[counts >= 5].index)
        categories = sorted(known_ids | {"__MISSING__", "__OTHER__"})
        for frame in (x_train, x_validation):
            values = frame["SUBMITTED_BY_ID"].astype("string").fillna("__MISSING__")
            values = values.where(values.isin(known_ids), "__OTHER__")
            frame["SUBMITTED_BY_ID"] = pd.Categorical(values, categories=categories)

    return x_train, x_validation


def make_model(task):
    settings = dict(
        n_estimators=145,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=110,
        reg_lambda=3.0,
        colsample_bytree=0.9,
        subsample=0.9,
        subsample_freq=1,
        random_state=42,
        n_jobs=3,
        verbosity=-1,
        max_bin=127,
    )
    if task == "clf":
        return LGBMClassifier(**settings)
    return LGBMRegressor(**settings)


def predict(train, validation, groups, task):
    x_train, x_validation = make_matrices(train, validation, groups)
    model = make_model(task)
    if task == "clf":
        model.fit(x_train, train["target_clf"])
        return model.predict_proba(x_validation)[:, 1]

    model.fit(x_train, np.log1p(train["target_reg"]))
    return np.maximum(np.expm1(model.predict(x_validation)), 0)


def earlier_training(data, start_date, gap_days):
    latest_allowed_submission = start_date - pd.Timedelta(days=gap_days)
    return data.loc[data["SUBMIT_DATE_UT"] < latest_allowed_submission].copy()


def tune_thresholds(train, groups, gap_days):
    boundary = int(len(train) * 0.75)
    validation = train.iloc[boundary:].copy()
    earlier = earlier_training(
        train.iloc[:boundary], validation.iloc[0]["SUBMIT_DATE_UT"], gap_days
    )
    if len(earlier) < 100 or earlier["target_clf"].nunique() != 2:
        raise ValueError("Not enough earlier labeled tickets for threshold tuning")

    p = predict(earlier, validation, groups, "clf")
    y = validation["target_clf"].to_numpy()
    thresholds = np.linspace(0.05, 0.85, 161)
    result = []

    for average in ("binary", "macro"):
        scores = np.asarray([
            f1_score(y, p >= threshold, average=average, zero_division=0)
            for threshold in thresholds
        ])
        indices = np.flatnonzero(np.isclose(scores, scores.max()))
        result.append(float(thresholds[indices[len(indices) // 2]]))
    return result


def evaluate(train, validation, groups, gap_days):
    threshold_positive, threshold_macro = tune_thresholds(train, groups, gap_days)
    probabilities = predict(train, validation, groups, "clf")
    durations = predict(train, validation, groups, "reg")
    y_clf = validation["target_clf"].to_numpy()

    return {
        "PR_AUC": average_precision_score(y_clf, probabilities),
        "F1_violation": f1_score(
            y_clf, probabilities >= threshold_positive, zero_division=0
        ),
        "F1_macro": f1_score(
            y_clf, probabilities >= threshold_macro, average="macro", zero_division=0
        ),
        "MAE": mean_absolute_error(validation["target_reg"], durations),
    }


def run(data, output_dir, gap_days):
    output_dir.mkdir(parents=True, exist_ok=True)
    split = int(len(data) * 0.8)
    all_groups = list(FEATURE_GROUPS)
    results = []
    print(f"Valid tickets: {len(data)} | Final holdout: {len(data) - split}", flush=True)
    print("Target duration summary:")
    print(data["target_reg"].describe(percentiles=[0.5, 0.9]).to_string())
    print("Allowed-time summary:")
    print(data["allowed_time"].describe(percentiles=[0.5, 0.9]).to_string())

    for fold_number, (train_idx, val_idx) in enumerate(
        TimeSeriesSplit(n_splits=3).split(np.arange(split)), start=1
    ):
        validation = data.iloc[val_idx].copy()
        train = earlier_training(
            data.iloc[train_idx], validation.iloc[0]["SUBMIT_DATE_UT"], gap_days
        )
        print(
            f"\nFold {fold_number}: train={len(train)}, validation={len(validation)}",
            flush=True,
        )
        baseline = evaluate(train, validation, all_groups, gap_days)

        for excluded_group in all_groups:
            subset = [group for group in all_groups if group != excluded_group]
            reduced = evaluate(train, validation, subset, gap_days)
            result = {
                "fold": fold_number,
                "feature": excluded_group,
                "PR_AUC_delta": baseline["PR_AUC"] - reduced["PR_AUC"],
                "F1_violation_delta": baseline["F1_violation"] - reduced["F1_violation"],
                "F1_macro_delta": baseline["F1_macro"] - reduced["F1_macro"],
                "MAE_benefit": reduced["MAE"] - baseline["MAE"],
            }
            results.append(result)
            print(
                f"  {excluded_group:23s} "
                f"PR-AUC={result['PR_AUC_delta']:+.4f} "
                f"F1+={result['F1_violation_delta']:+.4f} "
                f"Macro-F1={result['F1_macro_delta']:+.4f} "
                f"MAE benefit={result['MAE_benefit']:+.2f}",
                flush=True,
            )

    fold_results = pd.DataFrame(results)
    fold_results.to_csv(output_dir / "ablation_each_fold.csv", index=False)
    metrics = ["PR_AUC_delta", "F1_violation_delta", "F1_macro_delta", "MAE_benefit"]
    summary = fold_results.groupby("feature", as_index=False)[metrics].mean()
    for metric in metrics:
        positive_folds = (
            fold_results.groupby("feature")[metric]
            .apply(lambda values: int((values > 0).sum()))
        )
        summary[metric + "_positive_folds"] = summary["feature"].map(positive_folds)
    summary = summary.sort_values("PR_AUC_delta", ascending=False)
    summary.to_csv(output_dir / "ablation_summary.csv", index=False)
    print("\nAVERAGE ABLATION RESULTS", flush=True)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:+.4f}"), flush=True)

    validation = data.iloc[split:].copy()
    train = earlier_training(
        data.iloc[:split], validation.iloc[0]["SUBMIT_DATE_UT"], gap_days
    )
    holdout = []
    for name, groups in [
        ("without_ID", BASELINE_GROUPS),
        ("with_ID", BASELINE_GROUPS + ["SUBMITTED_BY_ID"]),
    ]:
        scores = evaluate(train, validation, groups, gap_days)
        holdout.append({"feature_set": name, **scores})

    holdout = pd.DataFrame(holdout)
    holdout.to_csv(output_dir / "final_holdout.csv", index=False)
    print("\nFINAL HOLDOUT", flush=True)
    print(holdout.to_string(index=False, float_format=lambda x: f"{x:.4f}"), flush=True)
    mae_without = holdout.loc[holdout.feature_set == "without_ID", "MAE"].iloc[0]
    mae_with = holdout.loc[holdout.feature_set == "with_ID", "MAE"].iloc[0]
    print(f"\nMAE reduction when ID is removed: {mae_with - mae_without:+.4f}")
    print(f"Results saved to: {output_dir.resolve()}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data/processed/cleaned_data.csv")
    parser.add_argument("--output", default="feature_selection_results_cleaned")
    parser.add_argument("--gap-days", type=int, default=30)
    args = parser.parse_args()
    if args.gap_days < 0:
        parser.error("--gap-days must be nonnegative")
    path = Path(args.csv)
    if not path.is_file():
        parser.error(f"Cannot find dataset: {path}")
    run(load_data(path), Path(args.output), args.gap_days)


if __name__ == "__main__":
    main()
