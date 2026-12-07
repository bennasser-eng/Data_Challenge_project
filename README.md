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
