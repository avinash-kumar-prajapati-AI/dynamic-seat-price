"""
Azure ML batch scoring script for the Seat Price Adjuster model.

This is the code_configuration.scoring_script referenced by
azure/batch_deployment.yml. Azure ML's batch endpoint runtime imports this
module once per worker and calls:
  - init()             when the worker starts, to load the model once.
  - run(mini_batch)     once per mini-batch of input file paths.

run() reads each predictions_input CSV (as produced by
src/synthetic_gen.py: a row_id column plus the FEATURE_COLS), scores it with
the loaded model, and returns one row per input row with row_id,
predicted_price, scored_at (UTC timestamp), and batch_id (the source file's
stem, e.g. "2026-07-08_predictions_input"). Azure ML's batch endpoint
(output_action: append_row) concatenates every mini-batch's returned rows
into one output file per job, written to the job's output path on the
workspace's default Blob datastore - this is how predictions end up logged
to Blob per the implementation plan, without this script talking to Blob
directly.

The model is loaded from AZUREML_MODEL_DIR (the path where Azure ML mounts
the registered model - see azure/batch_deployment.yml's `model:` reference)
rather than by querying the MLflow registry at run time, since batch
endpoint workers should not need workspace/MLflow credentials just to
serve an already-resolved model version.

CSV round-tripping loses dtype information, so CATEGORICAL_COLS come back
from pd.read_csv() as plain strings. They must be re-cast to pandas
'category' dtype before predicting: the LightGBM booster stores the
categorical mapping it learned at training time and only applies it to
columns it can recognize as categorical - passed as plain strings, it
raises "train and valid dataset categorical_feature do not match" instead
of silently mis-scoring.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import pandas as pd

from feature_schema import CATEGORICAL_COLS, FEATURE_COLS

_model = None


def init() -> None:
    global _model
    model_dir = Path(os.environ["AZUREML_MODEL_DIR"])
    model_path = next(model_dir.rglob("MLmodel")).parent
    _model = mlflow.pyfunc.load_model(str(model_path))


def run(mini_batch: list[str]) -> pd.DataFrame:
    scored_at = datetime.now(timezone.utc).isoformat()
    results = []

    for file_path in mini_batch:
        batch_id = Path(file_path).stem
        batch = pd.read_csv(file_path)
        for col in CATEGORICAL_COLS:
            batch[col] = batch[col].astype("category")

        predictions = _model.predict(batch[FEATURE_COLS])

        results.append(
            pd.DataFrame(
                {
                    "row_id": batch["row_id"],
                    "predicted_price": predictions,
                    "scored_at": scored_at,
                    "batch_id": batch_id,
                }
            )
        )

    return pd.concat(results, ignore_index=True)
