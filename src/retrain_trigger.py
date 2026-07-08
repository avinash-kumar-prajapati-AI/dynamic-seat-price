"""
Retrain trigger for the Seat Price Adjuster project.

Runs drift_monitor.run() and, if it flagged drift on any day, retrains the
LightGBM candidate on an augmented dataset - the original Clean_Dataset
plus every accumulated synthetic batch whose actual_price is now known
(via drift_monitor.load_joined_batch) - and registers the result as a new
version of seat-price-predictor through train.run(dataset_path=...).

Manual promotion gate: this script only registers the new model version -
it never touches the Azure ML batch deployment. The deployment stays
pinned to whichever version it was created/updated against. Promoting the
new version to production is a separate, explicit step:
    az ml batch-deployment create --file azure/batch_deployment.yml \
      --endpoint-name seat-price-batch-endpoint \
      --resource-group rg-seat-price-adjuster --workspace-name ml-seat-price-adjuster
(batch_deployment.yml's `model: azureml:seat-price-predictor@latest`
resolves to the newest version only when that command is run - see the
comment at the top of azure/batch_deployment.yml.)

Design notes (SOLID):
  - Single Responsibility: this module only decides whether/on-what-data to
    retrain. The join logic is reused from drift_monitor.load_joined_batch
    and the training/registration logic from train.run() - neither is
    duplicated here.

Run directly to execute the step-7 pipeline:
    python src/retrain_trigger.py
"""

from __future__ import annotations

import pandas as pd

import drift_monitor
import train
from feature_schema import FEATURE_COLS, TARGET_COL

AUGMENTED_DATASET_PATH = train.PROCESSED_DIR / "clean_dataset_augmented.parquet"


def build_augmented_dataset(batch_dates: list) -> pd.DataFrame:
    clean_df = pd.read_parquet(train.PROCESSED_DIR / "clean_dataset.parquet")

    new_rows = []
    for batch_date in batch_dates:
        joined = drift_monitor.load_joined_batch(batch_date)
        if joined is None:
            continue
        rows = joined[FEATURE_COLS].copy()
        rows[TARGET_COL] = joined["actual_price"]
        new_rows.append(rows)

    if not new_rows:
        return clean_df

    return pd.concat([clean_df[FEATURE_COLS + [TARGET_COL]]] + new_rows, ignore_index=True)


def run() -> None:
    metrics_df = drift_monitor.run()
    drift_rows = metrics_df[metrics_df["drift_detected"]]

    if drift_rows.empty:
        print("No drift detected - skipping retrain.")
        return

    first_drift_day = int(drift_rows.iloc[0]["day_index"])
    print(f"Drift detected starting day_index {first_drift_day} - retraining on augmented dataset.")

    augmented_df = build_augmented_dataset(metrics_df["batch_date"].tolist())
    AUGMENTED_DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    augmented_df.to_parquet(AUGMENTED_DATASET_PATH, index=False)

    train.run(dataset_path=AUGMENTED_DATASET_PATH)

    print(
        "New model version registered under 'seat-price-predictor'. "
        "The batch deployment is NOT updated automatically - promote it "
        "explicitly by re-running:\n"
        "  az ml batch-deployment create --file azure/batch_deployment.yml "
        "--endpoint-name seat-price-batch-endpoint "
        "--resource-group rg-seat-price-adjuster --workspace-name ml-seat-price-adjuster"
    )


if __name__ == "__main__":
    run()
