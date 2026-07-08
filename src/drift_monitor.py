"""
Drift monitor for the Seat Price Adjuster project.

Simulates the daily job described in the implementation plan's monitoring
step: for each day's predictions_input batch
(data/synthetic/*_predictions_input.csv), score it with the registered
model, join the result against that batch's lagged actuals file
(data/synthetic/*_actuals.csv, written ACTUALS_LAG_DAYS later - see
src/synthetic_gen.py), and track a trailing rolling MAE/RMSE.

In production this job would consume predictions already produced by the
deployed batch endpoint (src/score.py's output) rather than re-scoring
locally; here it re-scores locally against the same synthetic batches so
the monitor can be exercised without re-running dozens of real Azure batch
jobs just to accumulate a prediction history.

Drift is flagged when the trailing rolling MAE exceeds the baseline MAE by
more than DRIFT_THRESHOLD_PCT. The baseline is computed from the first
BASELINE_WINDOW_DAYS days, which precede synthetic_gen.py's regime shift at
day index REGIME_SHIFT_DAY - so a correctly working generator/monitor pair
should show drift appearing once the rolling window moves past that day.

Days without a matching actuals file are skipped rather than treated as
missing data. In this project that never actually happens: synthetic_gen.py
generates a fixed historical batch of input+actuals pairs upfront in one
run, so every input file already has its paired (lagged-name) actuals file
on disk. In a live deployment, where each day's batch is generated/scored
in real time, the most recent ACTUALS_LAG_DAYS days would genuinely lack
actuals yet, and this same skip logic would apply for that reason instead.

All per-day and rolling metrics are logged to MLflow (one run for the whole
monitoring pass, metrics keyed by day index) for visibility over time.

Design notes (SOLID):
  - Single Responsibility: this module only measures and reports drift; it
    does not retrain or promote models (see the retrain-trigger step).
  - Reuses synthetic_gen.load_registered_model() rather than duplicating
    the MLflow model-loading logic.

load_joined_batch(batch_date) returns a single day's feature rows merged
with their lagged actual_price (or None if either file isn't on disk yet).
It's exposed as its own function - not inlined into compute_daily_metrics -
so retrain_trigger.py can reuse the exact same join to assemble a retrain
dataset, instead of re-deriving the lag/file-lookup logic a second time.

Run directly to execute the step-6 pipeline:
    python src/drift_monitor.py
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import mlflow
import pandas as pd

from azure_config import get_azureml_mlflow_tracking_uri
from feature_schema import CATEGORICAL_COLS, FEATURE_COLS
from synthetic_gen import ACTUALS_LAG_DAYS, SYNTHETIC_DIR, load_registered_model

ROLLING_WINDOW_DAYS = 7
BASELINE_WINDOW_DAYS = 7
DRIFT_THRESHOLD_PCT = 0.15

INPUT_FILENAME_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})_predictions_input\.csv$")


@dataclass
class DailyMetrics:
    batch_date: date
    day_index: int
    mae: float
    rmse: float
    n_rows: int


def _score_batch(model, batch: pd.DataFrame) -> pd.Series:
    batch = batch.copy()
    for col in CATEGORICAL_COLS:
        batch[col] = batch[col].astype("category")
    return pd.Series(model.predict(batch[FEATURE_COLS]), index=batch.index)


def _find_input_files() -> list[tuple[date, Path]]:
    files = []
    for path in SYNTHETIC_DIR.glob("*_predictions_input.csv"):
        match = INPUT_FILENAME_RE.match(path.name)
        if match:
            files.append((date.fromisoformat(match.group(1)), path))
    return sorted(files)


def load_joined_batch(batch_date: date) -> pd.DataFrame | None:
    input_path = SYNTHETIC_DIR / f"{batch_date.isoformat()}_predictions_input.csv"
    if not input_path.exists():
        return None

    actuals_date = batch_date + timedelta(days=ACTUALS_LAG_DAYS)
    actuals_path = SYNTHETIC_DIR / f"{actuals_date.isoformat()}_actuals.csv"
    if not actuals_path.exists():
        return None

    batch = pd.read_csv(input_path)
    actuals = pd.read_csv(actuals_path)
    return batch.merge(actuals[["row_id", "actual_price"]], on="row_id", how="inner")


def compute_daily_metrics(model) -> list[DailyMetrics]:
    daily_metrics = []

    for day_index, (batch_date, _) in enumerate(_find_input_files()):
        joined = load_joined_batch(batch_date)
        if joined is None:
            continue

        predicted_price = _score_batch(model, joined)
        error = predicted_price - joined["actual_price"]
        daily_metrics.append(
            DailyMetrics(
                batch_date=batch_date,
                day_index=day_index,
                mae=error.abs().mean(),
                rmse=(error**2).mean() ** 0.5,
                n_rows=len(joined),
            )
        )

    return daily_metrics


def run() -> pd.DataFrame:
    mlflow.set_tracking_uri(get_azureml_mlflow_tracking_uri())
    mlflow.set_experiment("seat-price-drift-monitoring")

    model = load_registered_model()
    daily_metrics = compute_daily_metrics(model)
    if not daily_metrics:
        raise RuntimeError(
            "No day had both a predictions_input file and a matching actuals file - nothing to monitor."
        )

    metrics_df = pd.DataFrame([vars(d) for d in daily_metrics]).sort_values("day_index")
    metrics_df["rolling_mae"] = metrics_df["mae"].rolling(ROLLING_WINDOW_DAYS, min_periods=1).mean()
    metrics_df["rolling_rmse"] = metrics_df["rmse"].rolling(ROLLING_WINDOW_DAYS, min_periods=1).mean()

    baseline_mae = metrics_df["mae"].iloc[:BASELINE_WINDOW_DAYS].mean()
    metrics_df["drift_detected"] = metrics_df["rolling_mae"] > baseline_mae * (1 + DRIFT_THRESHOLD_PCT)

    with mlflow.start_run(run_name="drift-monitor"):
        mlflow.log_param("baseline_window_days", BASELINE_WINDOW_DAYS)
        mlflow.log_param("rolling_window_days", ROLLING_WINDOW_DAYS)
        mlflow.log_param("drift_threshold_pct", DRIFT_THRESHOLD_PCT)
        mlflow.log_metric("baseline_mae", baseline_mae)

        for _, row in metrics_df.iterrows():
            step = int(row["day_index"])
            mlflow.log_metric("daily_mae", row["mae"], step=step)
            mlflow.log_metric("daily_rmse", row["rmse"], step=step)
            mlflow.log_metric("rolling_mae", row["rolling_mae"], step=step)
            mlflow.log_metric("rolling_rmse", row["rolling_rmse"], step=step)

        first_drift = metrics_df[metrics_df["drift_detected"]]
        mlflow.log_metric("drift_detected", int(not first_drift.empty))
        if not first_drift.empty:
            mlflow.set_tag("first_drift_day_index", str(int(first_drift.iloc[0]["day_index"])))

    print(
        metrics_df[
            ["batch_date", "day_index", "mae", "rolling_mae", "drift_detected"]
        ].to_string(index=False)
    )
    return metrics_df


if __name__ == "__main__":
    run()
