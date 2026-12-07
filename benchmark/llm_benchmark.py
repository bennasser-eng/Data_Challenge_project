"""LLM as a tabular predictor for the SLA-violation task.

Protocol (same as the manual test):
- chronological train/test split (test = latest 17%), censoring filter on train
- the LLM sees only train statistics + a few labelled train examples (few-shot)
- it predicts each sampled test row from its features only (no label)
- evaluation is done afterwards, on aggregate metrics only

Usage:
    export GROQ_API_KEY="..."
    python benchmark/llm_benchmark.py --n 100 --model llama-3.3-70b-versatile
    python benchmark/llm_benchmark.py --n 20 --dry-run   # print the prompt, no API call
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_data.csv"
OUT_DIR = PROJECT_ROOT / "results" / "llm"

ORIGIN_COLS = [
    "Email",
    "Front_Office",
    "Phone",
    "Shopping_Cart",
    "Webservice_CS_Platform",
    "Webservice_ES_Platform",
    "Webservice_EvO_Platform",
]
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_split(test_size: float = 0.17) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronological split + censoring filter on train (label known only at closing)."""
    df = pd.read_csv(DATA_PATH, parse_dates=["SUBMIT_DATE_UT"])
    df = df.sort_values("SUBMIT_DATE_UT").reset_index(drop=True)
    n_test = int(len(df) * test_size)
    train, test = df.iloc[:-n_test].copy(), df.iloc[-n_test:].copy()
    cutoff = test["SUBMIT_DATE_UT"].min()
    end_train = train["SUBMIT_DATE_UT"] + pd.to_timedelta(train["target_reg"], unit="h")
    return train[end_train <= cutoff], test


def origin_of(row: pd.Series) -> str:
    for col in ORIGIN_COLS:
        if row[col] == 1:
            return col
    return "unknown"


def row_features(row: pd.Series) -> dict:
    """Features known at ticket opening, as the LLM will see them."""
    return {
        "is_incident": int(row["is_incident"]),
        "urgency": int(row["URGENCY_VALUE"]),
        "impact": int(row["IMPACT_VALUE"]),
        "sla_delay_h": float(row["SLA_DELAY"]),
        "allowed_h": round(float(row["allowed_time"]), 1),
        "origin": origin_of(row),
        "hour": int(row["submit_hour"]),
        "day_of_week": int(row["submit_dayofweek"]),
        "submitter": None if pd.isna(row["SUBMITTED_BY_ID"]) else int(row["SUBMITTED_BY_ID"]),
    }


def train_stats(train: pd.DataFrame) -> dict:
    return {
        "n_train": len(train),
        "violation_rate": round(float(train["target_clf"].mean()), 3),
        "violation_by_is_incident": train.groupby("is_incident")["target_clf"]
        .mean().round(3).to_dict(),
        "violation_by_urgency": train.groupby("URGENCY_VALUE")["target_clf"]
        .mean().round(3).to_dict(),
        "violation_by_origin": {
            col: round(float(train.loc[train[col] == 1, "target_clf"].mean()), 3)
            for col in ORIGIN_COLS
        },
        "violation_by_sla_delay": train.groupby("SLA_DELAY")["target_clf"]
        .mean().round(3).to_dict(),
        "median_allowed_h": round(float(train["allowed_time"].median()), 1),
        "median_duration_h": round(float(train["target_reg"].median()), 1),
    }


def few_shot_examples(train: pd.DataFrame, n_per_class: int = 10, seed: int = 42) -> list[dict]:
    examples = []
    for label in (0, 1):
        sample = train[train["target_clf"] == label].sample(n=n_per_class, random_state=seed)
        for _, row in sample.iterrows():
            example = row_features(row)
            example["violated"] = int(label)
            examples.append(example)
    np.random.RandomState(seed).shuffle(examples)
    return examples


# --------------------------------------------------------------------------- #
# LLM call
# --------------------------------------------------------------------------- #
SYSTEM_PROMPT = """You predict whether an IT support ticket will violate its SLA.
A ticket is violated (1) when its resolution time exceeds the allowed time,
otherwise it is not violated (0). You only see information known at ticket
opening. Answer with JSON only: {"p": <probability of violation, 0 to 1>,
"pred": <0 or 1>}. Use pred 1 when p >= 0.5."""


def build_user_prompt(stats: dict, examples: list[dict], row: dict) -> str:
    return (
        "Train statistics (48k tickets):\n"
        f"{json.dumps(stats, indent=2)}\n\n"
        "Labelled train examples:\n"
        f"{json.dumps(examples, indent=2)}\n\n"
        "Predict this ticket:\n"
        f"{json.dumps(row, indent=2)}"
    )


def call_llm(api_key: str, model: str, system: str, user: str, retries: int = 3) -> dict:
    """One chat completion, returns the parsed {"p": ..., "pred": ...}."""
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": 0,
        "response_format": {"type": "json_object"},
    }
    last_error = None
    for attempt in range(retries):
        try:
            resp = requests.post(GROQ_URL, headers=headers, json=payload, timeout=60)
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
            return json.loads(content)
        except Exception as exc:  # noqa: BLE001 - retry then fail loudly
            last_error = exc
            time.sleep(2 ** attempt)
    raise RuntimeError(f"LLM call failed after {retries} attempts: {last_error}")


# --------------------------------------------------------------------------- #
# Run + evaluate
# --------------------------------------------------------------------------- #
def run(n: int, model: str, api_key: str, seed: int = 7) -> tuple[list[dict], list[int]]:
    train, test = load_split()
    stats = train_stats(train)
    examples = few_shot_examples(train)

    sample = pd.concat([
        test[test["target_clf"] == 0].sample(n=int(n * 0.79), random_state=seed),
        test[test["target_clf"] == 1].sample(n=n - int(n * 0.79), random_state=seed),
    ]).sample(frac=1, random_state=seed).reset_index(drop=True)

    predictions, labels = [], []
    for i, (_, row) in enumerate(sample.iterrows()):
        features = row_features(row)
        answer = call_llm(api_key, model, SYSTEM_PROMPT,
                          build_user_prompt(stats, examples, features))
        predictions.append({"i": i, "p": float(answer["p"]), "pred": int(answer["pred"])})
        labels.append(int(row["target_clf"]))
        if (i + 1) % 10 == 0:
            print(f"  {i + 1}/{n} predicted", flush=True)
    return predictions, labels


def evaluate(predictions: list[dict], labels: list[int]) -> dict:
    y_pred = [d["pred"] for d in predictions]
    y_prob = [d["p"] for d in predictions]
    return {
        "n": len(labels),
        "true_violated": int(sum(labels)),
        "predicted_violated": int(sum(y_pred)),
        "f1_macro": round(float(f1_score(labels, y_pred, average="macro")), 3),
        "f1_violated": round(float(f1_score(labels, y_pred, pos_label=1)), 3),
        "precision_violated": round(float(precision_score(labels, y_pred, pos_label=1, zero_division=0)), 3),
        "recall_violated": round(float(recall_score(labels, y_pred, pos_label=1)), 3),
        "roc_auc": round(float(roc_auc_score(labels, y_prob)), 3),
        "confusion_VN_FP_FN_VP": confusion_matrix(labels, y_pred).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="LLM benchmark for SLA violation.")
    parser.add_argument("--n", type=int, default=100, help="test rows to predict (default: 100)")
    parser.add_argument("--model", default="llama-3.3-70b-versatile",
                        help="Groq model (default: llama-3.3-70b-versatile)")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the prompt for the first row, call no API")
    args = parser.parse_args()

    train, test = load_split()
    stats = train_stats(train)
    examples = few_shot_examples(train)
    first_row = row_features(test.iloc[0])

    if args.dry_run:
        print(SYSTEM_PROMPT)
        print(build_user_prompt(stats, examples, first_row))
        return

    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise SystemExit("GROQ_API_KEY is not set. Export it first: export GROQ_API_KEY='...'")

    print(f"Predicting {args.n} test rows with {args.model} ...")
    predictions, labels = run(args.n, args.model, api_key)
    metrics = evaluate(predictions, labels)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "predictions.json").write_text(json.dumps(predictions, indent=2))
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print("\nMetrics:")
    print(json.dumps(metrics, indent=2))
    print(f"\nSaved to {OUT_DIR}")


if __name__ == "__main__":
    main()
