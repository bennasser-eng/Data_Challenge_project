### EasyVista — SLA Prediction in ITSM
Data Science challenge, Master 2 Data Science, UFR IM2AG.
Started 2 November 2026.
Team 3 "Latent-Vista"

### Goal
Predict, at ticket opening time, for IT service tickets:
1. **Classification** — will the ticket violate its SLA?
2. **Regression** — how long will the ticket take to resolve?


### Data
- Raw: `data/raw/raw_EV_data_challenge.csv` — 64,175 tickets, 13 columns, opened 2022-09-16 to 2024-09-16.
- Cleaned: `data/processed/cleaned_data.csv` — **58,876 rows × 21 columns**.

* Scope: Incidents + Service Requests only (Change and Problem tickets have no SLA). 
* Violation rate **24.7%**. Median resolution time **12.7 h** (mean 236 h, highly skewed).
  

### Modelling protocol
- **Chronological split**: last 17% of tickets = test (10,009 rows).
  Train = 48,867 rows, reduced to **48,160 by the censoring filter**.
- **Censoring filter**: a training ticket whose label was not yet known at the test start (END > first test SUBMIT date) is removed from train.
  The label is only known at closing; the test set is never filtered.
- **Features (15)**: category, urgency, impact, SLA_DELAY, `allowed_time` (MAX − SUBMIT, in log1p), submitter history, 7 origin one-hots,
  submit hour, day of week.
- **Excluded (leakage / not known at opening)**: `nb_actions`,
  `LAST_DONE_BY_ID`, `STATUS_EN`, `END_DATE_UT`.
- **Regression target**: `log1p(resolution hours)`, evaluated with MAE
  on the log scale (`MAE_log`). Raw `target_reg` is never modelled.
- **Thresholds** are tuned on out-of-fold train predictions, never on test.

### Project structure

```
├── data/
│   ├── raw/                  # raw_EV_data_challenge.csv
│   └── processed/            # cleaned_data.csv
├── src/
│   ├── transformers.py       # HistoriqueSubID
│   ├── models.py             # pipelines + hyperparameter grids
│   └── training_utils.py     # tune / retrain / evaluate
├── benchmark/
│   ├── run_classification_benchmark.py
│   ├── run_regression_benchmark.py
│   
├── experiments/
│    ├── 01_test_auto_ml_reg.py 
│    ├── 02_test_auto_ml_clf.py
│    ├── llm_benchmark.py      # LLM-as-predictor (Groq)
│    ├── 01_feature_selection_boruta.py
│    └── 02_feature_selection_ablation.py
├── notbooks/
│    ├── EDA_EasyVista.ipynb
├── pyproject.toml / uv.lock     # dependencies (uv)
├── Dockerfile                  # benchmark image
├── README.md
└── journal.md

```

### Setup

```bash
uv sync                 # install everything from uv.lock
```
Docker (benchmark only, optional — `uv.lock` already freezes the
environment, so Docker adds nothing for this pure-Python project):

```bash
docker build -t easyvista-benchmark .
docker run -v ./benchmark:/app/benchmark easyvista-benchmark
```

Data is copied into the image (frozen, 7.3 MB); benchmark scripts are mounted as a volume while they change.


### How to run

```bash
# Full classification benchmark (tuning + retrain + evaluation)
uv run python benchmark/run_classification_benchmark.py

# Full regression benchmark
uv run python benchmark/run_regression_benchmark.py

# One model at a time (shared runner)
uv run clf-benchmark --models LightGBM
uv run reg-benchmark --models XGBoost
```

### Models

Classification and regression pipelines in `src/models.py`:
Dummy, LogisticRegression / Ridge, SVC / SVR, RandomForest, LightGBM, XGBoost, **CatBoost** (submitter ID as native categorical), KNN, GaussianNB (classification only), DecisionTree.

Submitter history is tested three ways: naive `HistoriqueSubID`,
sklearn `TargetEncoder` (smoothing + cross-fitting), and CatBoost's
native ordered target encoding. AutoGluon (ensemble + MLP) is run
separately, with the submitter ID passed as a category.

### Results (test set, censored split)

#### Classification — tuned models

| Model | F1 | ROC-AUC |
|---|---|---|
| LightGBM | **0.589** | 0.695 |
| RandomForest | 0.584 | 0.676 |
| XGBoost | 0.583 | 0.693 |
| LogisticRegression | 0.565 | 0.671 |
| SVC | 0.550 | 0.674 |
| Dummy (stratified) | 0.503 | 0.504 |

#### Regression — tuned models, log scale

| Model | MAE_log | RMSE_log | R² |
|---|---|---|---|
| XGBoost | **1.315** | 1.676 | 0.411 |
| LightGBM | 1.328 | 1.684 | 0.405 |
| SVR | 1.338 | 1.803 | 0.318 |
| RandomForest | 1.364 | 1.702 | 0.393 |
| Ridge | 1.528 | 1.861 | 0.274 |
| Dummy (median) | 1.936 | 2.184 | −0.000 |

#### Threshold tuning
| Model | Threshold | F1 macro | F1 violated | Precision | Recall |
|---|---|---|---|---|---|
| CatBoost (native ID) | 0.46 | 0.587 | 0.296 | 0.484 | 0.213 |
| CatBoost (native ID) | 0.21 | 0.557 | **0.422** | 0.300 | 0.711 |
| LightGBM + TargetEncoder | 0.45 | 0.585 | 0.297 | 0.460 | 0.219 |
| LightGBM + TargetEncoder | 0.25 | **0.595** | 0.420 | 0.329 | 0.581 |

#### Submitter history, fixed hyperparameters (Nov 30)

| Setup | F1 macro | ROC-AUC | PR-AUC | MAE_log |
|---|---|---|---|---|
| LightGBM, no history | 0.553 | 0.697 | 0.400 | 1.317 |
| LightGBM + HistoriqueSubID | 0.578 | 0.702 | 0.395 | 1.331 |
| LightGBM + TargetEncoder | 0.560 | 0.708 | 0.404 | 1.314 |
| CatBoost, no ID | 0.562 | 0.701 | 0.404 | 1.308 |
| CatBoost, native ID | 0.563 | **0.711** | **0.409** | **1.297** |

AutoGluon regression (partial run, no neural nets at the time):
WeightedEnsemble_L2 **MAE_log 1.295**. LLM-as-predictor (300 sealed
test rows): F1 macro 0.605, ROC-AUC 0.663.

### Key findings

- **The ceiling is in the data, not in the models.** Every model family plateaus at the same level (F1 ≈ 0.58–0.59, ROC ≈ 0.70,
  MAE_log ≈ 1.30). Best single opening-time signal: `allowed_time`
  vs. median duration. Max Cramér's V ≈ 0.18.
- **Submitter history helps classification, slightly hurts regression**
  with the naive encoding; TargetEncoder and CatBoost's native encoding
  fix the ranking (best ROC 0.711, best MAE_log 1.297).
- **The operating point is a business choice, not a model choice.**
  Threshold ≈ 0.45 maximises F1 macro; ≈ 0.21–0.25 maximises
  violated-class F1 (recall 0.58–0.71) at the cost of many false alerts.
- The censoring filter (707 tickets) barely moves the scores — it
  corrects the protocol, it does not change the ceiling.

### Open questions

- Operating point: balanced F1 (≈ 0.45) or catch violations (≈ 0.21–0.25)?
- Drop `IMPACT_VALUE`? (Cramér's V 0.018 — removing it costs ~nothing.)
- Keep or drop tickets resolved in under 6 minutes?
- EDA notebook: the two fixes above.
- Still to obtain: official deadline, evaluation metrics, deliverables,
  and answers to the EDA questions (account 11169, business calendar,
  prediction moment, SLA pause while waiting for the user).