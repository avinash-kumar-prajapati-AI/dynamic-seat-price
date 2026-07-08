# dynamic-seat-price

**End-to-end MLOps pipeline for dynamic airline seat pricing** — training/model comparison, MLflow registry, Azure ML batch deployment, synthetic data simulation, drift monitoring, and an automated (but manually-gated) retrain loop.

![Python](https://img.shields.io/badge/python-3.10-blue?logo=python&logoColor=white)
![scikit--learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikit-learn&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-02569B?logo=lightgbm&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-0194E2?logo=mlflow&logoColor=white)
![Azure ML](https://img.shields.io/badge/Azure%20ML-0078D4?logo=microsoftazure&logoColor=white)
![pytest](https://img.shields.io/badge/tested%20with-pytest-0A9EDC?logo=pytest&logoColor=white)
![Status](https://img.shields.io/badge/status-active-success)

---

## What this project is

A model that predicts airline ticket price from flight features (route, airline, class, stops, duration, days-left-to-departure), deployed the way a real pricing system would be: trained and compared against baselines, registered in a model registry, served through a scheduled batch-scoring endpoint, monitored for prediction drift against ground truth, and retrained through an explicit (not silently automatic) promotion process.

It is built as a **learning project** — every script is short, single-purpose, and documented so you can read `src/*.py` top to bottom and understand exactly what it does and why. If you're new to MLOps concepts (model registry, batch endpoints, drift monitoring, promotion gates), this repo is meant to be a working, reproducible example of all of them together, at small scale.

**Dataset:** [Kaggle flight price dataset](https://www.kaggle.com/datasets/shubhambathwal/flight-price-prediction) (`Clean_Dataset.csv`, ~300k rows). `business.csv`/`economy.csv` from the same source were evaluated and **deliberately excluded** — see [Step 1](#step-1--data-prep) for why.

---

## Architecture

```
Clean_Dataset.csv
      │
      ▼
 data_prep.py ──► data/processed/clean_dataset.parquet
      │
      ▼
  train.py ──► MLflow experiment "seat-price-baseline-comparison"
      │             (LinReg vs RandomForest vs LightGBM)
      │
      ▼
  registers LightGBM ──► Azure ML Model Registry: "seat-price-predictor"
                                │
                                ▼
synthetic_gen.py ──► data/synthetic/*_predictions_input.csv   ─┐
      │              data/synthetic/*_actuals.csv (lagged)     │
      ▼                                                        │
azure/batch_endpoint.yml + batch_deployment.yml                │
      │  (score.py runs on Azure ML compute cluster)           │
      ▼                                                        │
  predictions.csv (Azure Blob) ◄──────────────────────────────┘
      │
      ▼
drift_monitor.py ──► joins predictions vs lagged actuals
      │               rolling MAE/RMSE vs baseline threshold
      ▼
retrain_trigger.py ──► if drift: retrain on augmented data,
                        register NEW model version
                        (does NOT touch the live deployment —
                         promotion is a separate, explicit step)
```

---

## Project structure

```
dynamic_price/
├── data/
│   ├── raw/                  Clean_Dataset.csv, business.csv, economy.csv (not in git)
│   ├── processed/            cleaned parquet output of data_prep.py (not in git)
│   └── synthetic/            daily batches from synthetic_gen.py (not in git)
├── src/
│   ├── feature_schema.py     shared feature-column contract (single source of truth)
│   ├── azure_config.py       shared Azure workspace identifiers + MLflow tracking URI
│   ├── data_prep.py          Step 1: load + clean training data
│   ├── train.py              Step 2/3: train, compare, register best model
│   ├── synthetic_gen.py      Step 4: generate simulated daily batches + regime shift
│   ├── score.py              Step 5: Azure ML batch-endpoint scoring script
│   ├── drift_monitor.py      Step 6: rolling drift detection vs baseline
│   └── retrain_trigger.py    Step 7: conditional retrain + manual promotion gate
├── azure/
│   ├── environment.yml       conda env for the batch deployment container
│   ├── batch_endpoint.yml    Azure ML batch endpoint definition
│   ├── batch_deployment.yml  Azure ML batch deployment definition
│   └── schedule.yml          best-effort reference for a daily cron trigger (see file header)
├── tests/
│   ├── conftest.py
│   └── test_input_robustness.py   Step 8: documented model behavior on bad input
├── mlruns/                   local MLflow artifacts cache (not in git)
├── .env                      TENANT_ID / SUBSCRIPTION_ID (not in git)
└── ImplementationPlan.md     the original project spec this repo implements
```

---

## Prerequisites

- Python 3.10 (a conda env or `venv` both work — examples below use conda)
- An Azure subscription with permission to create a resource group + Azure ML workspace
- [Azure CLI](https://learn.microsoft.com/cli/azure/install-azure-cli) with the `ml` extension: `az extension add -n ml`
- Logged in: `az login`

## Setup

```bash
conda create -n envSKlearn python=3.10
conda activate envSKlearn
pip install pandas numpy scikit-learn lightgbm pyarrow mlflow==2.19.0 azureml-mlflow python-dotenv pytest

# Azure ML CLI extension
az extension add -n ml

# put your own values in .env (gitignored)
echo 'TENANT_ID="<your-tenant-id>"' >> .env
echo 'SUBSCRIPTION_ID="<your-subscription-id>"' >> .env
az login --tenant "<your-tenant-id>"
```

Drop the Kaggle CSVs into `data/raw/`: `Clean_Dataset.csv`, `business.csv`, `economy.csv`.

**Provision the Azure ML workspace once** (names below match what `src/azure_config.py` expects — change both if you use different names):

```bash
az group create --name rg-seat-price-adjuster --location <region-your-subscription-allows>
az ml workspace create --name ml-seat-price-adjuster \
  --resource-group rg-seat-price-adjuster --location <same-region>
az ml compute create --name cpu-cluster --type AmlCompute \
  --min-instances 0 --max-instances 1 --size Standard_DS2_v2 \
  --resource-group rg-seat-price-adjuster --workspace-name ml-seat-price-adjuster
```

> **Note on region:** some subscriptions (e.g. Azure for Students) restrict which regions you can deploy to via an "Allowed resource deployment regions" policy. If workspace creation fails with `RequestDisallowedByAzure`, run `az policy assignment list` and check `parameters.listOfAllowedLocations` for the regions actually available to you.

---

## Step-by-step walkthrough

Run these in order — each step's output feeds the next.

### Step 1 — Data prep
```bash
python src/data_prep.py
```
Loads `Clean_Dataset.csv`, drops the stray index column, writes `data/processed/clean_dataset.parquet`.

**Design decision:** `business.csv`/`economy.csv` are not used anywhere in this pipeline. They cover the same 30 routes as `Clean_Dataset.csv` (so route coverage alone wouldn't disqualify them), but they have **no `days_left` column and no way to derive one** (no booking date is recorded, only flight date) — and `days_left` is the core feature for a *dynamic* pricing model. This was verified, not assumed: see the git history of `src/data_prep.py` for the exploration.

### Step 2 — Train, compare, and register
```bash
python src/train.py
```
Trains three regressors on an 80/20 split, each as its own MLflow run under experiment `seat-price-baseline-comparison`:

| model | MAE | RMSE | R² | training time |
|---|---|---|---|---|
| Random Forest (`n_estimators=100`, `max_depth=12`) | 2142.7 | 3998.5 | 0.969 | ~70s |
| **LightGBM** | 2291.2 | 3921.3 | **0.970** | **~6s** |
| Linear Regression | 4553.3 | 6761.7 | 0.911 | ~0.6s |

LightGBM is registered as `seat-price-predictor` in the Azure ML model registry (`mlflow.lightgbm.log_model(..., registered_model_name=...)`) — it wins on RMSE/R² and trains ~10x faster than Random Forest, and it handles the categorical features (`airline`, `class`, `stops`, etc.) natively instead of needing one-hot encoding. Only the model that gets registered has its artifact uploaded — the two baseline models only log metrics, both to keep the registry clean and because a large Random Forest pickle repeatedly failed to upload over a slow connection.

Re-running this script always creates a new model version (MLflow auto-increments).

### Step 3 — Model registration
Folded into Step 2 above (`train.py` registers automatically) — there's no separate script.

### Step 4 — Synthetic data generator
```bash
python src/synthetic_gen.py
```
Generates 28 simulated days of batch-scoring input, each day producing:
- `data/synthetic/YYYY-MM-DD_predictions_input.csv` — 200 synthetic flight rows (feature distributions fit empirically from `Clean_Dataset.csv`)
- `data/synthetic/YYYY-MM-DD_actuals.csv` — ground-truth prices for that batch, written under a filename dated **2 days later** to simulate real-world label latency. Ground truth = the registered model's own prediction + injected noise (not independent random prices), so a well-calibrated model should score close to it.

A **regime shift** is baked in at day index 22: the noise and stop-distribution config changes, creating a deliberate, detectable drift signal for Step 6 to catch.

### Step 5 — Azure ML batch deployment
```bash
az ml batch-endpoint create --file azure/batch_endpoint.yml \
  --resource-group rg-seat-price-adjuster --workspace-name ml-seat-price-adjuster

az ml batch-deployment create --file azure/batch_deployment.yml \
  --endpoint-name seat-price-batch-endpoint \
  --resource-group rg-seat-price-adjuster --workspace-name ml-seat-price-adjuster

az ml batch-endpoint update --name seat-price-batch-endpoint \
  --set defaults.deployment_name=seat-price-batch-deployment \
  --resource-group rg-seat-price-adjuster --workspace-name ml-seat-price-adjuster
```
`src/score.py` is the scoring script: `init()` loads the registered model from `AZUREML_MODEL_DIR`, `run(mini_batch)` scores each file and returns `row_id, predicted_price, scored_at, batch_id` per row. Azure ML's batch endpoint (`output_action: append_row`) concatenates every mini-batch's rows into one output file per job, written to Blob storage automatically.

**Test it:**
```bash
az ml batch-endpoint invoke --name seat-price-batch-endpoint \
  --input data/synthetic \
  --resource-group rg-seat-price-adjuster --workspace-name ml-seat-price-adjuster
```

**Gotcha worth knowing:** `pd.read_csv()` loses dtype information, so the categorical feature columns come back as plain strings. LightGBM's booster stores the categorical mapping it learned at training time and only applies it to columns it recognizes as `category` dtype — passed as plain strings, it raises `"train and valid dataset categorical_feature do not match"` instead of silently mis-scoring. `score.py` re-casts those columns before predicting; see its docstring.

### Step 6 — Drift monitoring
```bash
python src/drift_monitor.py
```
For each day with both a `predictions_input` and matching (lagged) `actuals` file, scores the batch, joins predictions against ground truth, computes daily MAE/RMSE, and a 7-day rolling MAE/RMSE. Drift is flagged when the rolling MAE exceeds a baseline (the first 7 days' average) by more than 15%. All metrics are logged to MLflow (`seat-price-drift-monitoring` experiment) as a time series.

Real output from this repo's own synthetic data — note the clean jump exactly at the regime-shift boundary (day 22):

```
day_index   mae   rolling_mae  drift_detected
       21  235.8   237.4        False
       22  945.4   340.6        True   ← regime shift kicks in
       23  948.9   440.4        True
       ...
```

### Step 7 — Retrain trigger
```bash
python src/retrain_trigger.py
```
Runs the Step 6 drift check; if any day was flagged, builds an augmented training set (original `Clean_Dataset.csv` rows + every synthetic batch row whose ground truth is now known) and retrains via `train.run(dataset_path=...)`, registering a new `seat-price-predictor` version.

**Manual promotion gate:** this script *never* touches the live batch deployment. A new model version sits in the registry until a human explicitly re-runs:
```bash
az ml batch-deployment create --file azure/batch_deployment.yml \
  --endpoint-name seat-price-batch-endpoint \
  --resource-group rg-seat-price-adjuster --workspace-name ml-seat-price-adjuster
```
(`batch_deployment.yml` references `azureml:seat-price-predictor@latest`, which resolves to the newest version only at the moment that command runs — it is not a live pointer.)

### Step 8 — Input validation tests
```bash
pytest tests/test_input_robustness.py -v
```
Documents actual (not assumed) model behavior under malformed input:

| injected value | result |
|---|---|
| null in a **numeric** feature (`duration`, `days_left`) | **raises** `ValueError` |
| null in a **categorical** feature | silently predicts — no error |
| negative `duration`/`days_left` | silently predicts — no bounds checking |
| absurd `days_left` (e.g. 999999) | silently predicts — no range checking |
| unseen category (e.g. unknown airline) | silently predicts — LightGBM maps it to "missing" |

**Why this matters operationally:** `score.py` calls `model.predict()` once on an entire mini-batch file (~200 rows). A single bad row with a null numeric value would fail scoring for **every row in that file**, not just itself — this suite exists to make that risk visible, not to fix it silently.

---

## Design principles (SOLID), applied concretely

- **Single Responsibility** — each `src/*.py` file does one job: `data_prep.py` only cleans data, `train.py` only trains/compares/registers, `score.py` only scores a batch, `drift_monitor.py` only measures drift. `feature_schema.py` exists purely so the feature-column contract has one home instead of being copy-pasted into training, scoring, and generation code.
- **Open/Closed** — adding a 4th model to `train.py` means adding one `ModelSpec` entry to `MODEL_SPECS`; the training loop (`train_and_log`) never changes. The regime shift in `synthetic_gen.py` is a second config value plus a date boundary, not a branch inside the generation logic.
- **Liskov Substitution** — every `ModelSpec` produces an sklearn-compatible estimator (`fit`/`predict`), so `train_and_log()` treats Linear Regression, Random Forest, and LightGBM identically.
- **Interface Segregation** — `score.py` (production scoring) depends only on the lightweight `feature_schema.py`, not on `train.py`'s scikit-learn/LightGBM training-time dependencies.
- **Dependency Inversion** — `train.py`/`retrain_trigger.py` depend on the `ModelSpec` abstraction and an injectable `dataset_path`, not on a hardcoded model class or file path — this is what let `retrain_trigger.py` reuse `train.run()` unchanged for the augmented-data retrain.

---

## Known limitations

- `duration` is sampled independently of route/stops in `synthetic_gen.py` (not conditionally) — there isn't enough data per exact (route, stops) combination across all 30 routes to fit a reliable conditional distribution. Fine for driving inference simulation and drift detection; not a realistic flight-duration model.
- `azure/schedule.yml` is a best-effort reference, not verified against this workspace — Azure ML's CLI doesn't have one first-class YAML shape for "invoke a batch endpoint on a cron schedule," so treat it as a starting point (see the file's own header comment).
- `retrain_trigger.py` currently folds in *all* accumulated synthetic days when building the retrain set, not just the days after drift was first detected. Filtering to `day_index >= first_drift_day` is a one-line change if you want retrain to only see the drifted window.

---

## License

Not yet specified.
