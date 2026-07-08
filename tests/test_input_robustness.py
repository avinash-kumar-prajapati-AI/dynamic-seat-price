"""
Input robustness tests for the Seat Price Adjuster model (implementation
plan step 8). These document actual discovered behavior of the registered
model under malformed input, rather than assumed/desired behavior:

  - A null in a NUMERIC feature (duration, days_left) RAISES ValueError.
    LightGBM refuses to score a column that ends up as pandas object dtype
    (which is what a bare None assignment produces on a float64 column).
  - A null in a CATEGORICAL feature does NOT raise: pandas 'category' dtype
    represents it as NaN and LightGBM treats it as a valid missing value.
  - Negative duration/days_left do NOT raise: nothing in the pipeline
    enforces physical bounds, so the model silently extrapolates.
  - An absurd days_left (e.g. 999999) does NOT raise, for the same reason.
  - An unseen categorical value (an airline/city not in training) does NOT
    raise: LightGBM maps it to the same "missing" bucket as a null.

Production implication: src/score.py calls model.predict() once on an
entire mini-batch file (currently one CSV of ~200 rows - see
azure/batch_deployment.yml's mini_batch_size). Since a single row with a
null numeric feature raises, that ONE row would fail scoring for every row
in that file, not just itself. These tests exist to make that risk visible
and pin down current behavior as a regression baseline - they don't change
score.py's behavior.

Requires network access to the Azure ML workspace (loads the registered
seat-price-predictor model once per test session via the session-scoped
`model` fixture).

Run with:
    pytest tests/test_input_robustness.py
"""

from __future__ import annotations

import mlflow
import pandas as pd
import pytest
from azure_config import get_azureml_mlflow_tracking_uri
from feature_schema import CATEGORICAL_COLS, FEATURE_COLS
from synthetic_gen import load_registered_model


@pytest.fixture(scope="session")
def model():
    mlflow.set_tracking_uri(get_azureml_mlflow_tracking_uri())
    return load_registered_model()


@pytest.fixture
def base_row() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "airline": "Indigo",
                "source_city": "Delhi",
                "departure_time": "Morning",
                "stops": "zero",
                "arrival_time": "Morning",
                "destination_city": "Mumbai",
                "class": "Economy",
                "duration": 2.5,
                "days_left": 10,
            }
        ]
    )


def _predict(model, row: pd.DataFrame):
    row = row.copy()
    for col in CATEGORICAL_COLS:
        row[col] = row[col].astype("category")
    return model.predict(row[FEATURE_COLS])


def test_baseline_row_predicts_a_finite_positive_price(model, base_row):
    prediction = _predict(model, base_row)
    assert len(prediction) == 1
    assert prediction[0] > 0


@pytest.mark.parametrize("numeric_col", ["duration", "days_left"])
def test_null_numeric_feature_raises(model, base_row, numeric_col):
    row = base_row.copy()
    row[numeric_col] = None
    with pytest.raises(ValueError, match="pandas dtypes must be int, float or bool"):
        _predict(model, row)


def test_null_categorical_feature_does_not_raise(model, base_row):
    row = base_row.copy()
    row["airline"] = None
    prediction = _predict(model, row)
    assert len(prediction) == 1


@pytest.mark.parametrize("numeric_col", ["duration", "days_left"])
def test_negative_numeric_feature_does_not_raise(model, base_row, numeric_col):
    row = base_row.copy()
    row[numeric_col] = -10
    prediction = _predict(model, row)
    assert len(prediction) == 1


def test_out_of_range_days_left_does_not_raise(model, base_row):
    row = base_row.copy()
    row["days_left"] = 999_999
    prediction = _predict(model, row)
    assert len(prediction) == 1


@pytest.mark.parametrize("categorical_col", ["airline", "source_city"])
def test_unseen_categorical_value_does_not_raise(model, base_row, categorical_col):
    row = base_row.copy()
    row[categorical_col] = "not-a-real-value-seen-in-training"
    prediction = _predict(model, row)
    assert len(prediction) == 1
