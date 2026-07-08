"""
Baseline model comparison for the Seat Price Adjuster project.

Trains three regressors on Clean_Dataset and logs each as a separate MLflow
run: Linear Regression (baseline), Random Forest (RAM-capped depth), and
LightGBM (final candidate, uses native categorical handling instead of
one-hot encoding).

The `flight` column (e.g. "SG-8709") is dropped from the feature set: it is
a near-unique flight identifier (~1300+ values), not a generalizable
feature, and one-hot encoding it would explode dimensionality for no
predictive benefit.

Only the model that will actually be registered (currently LightGBM, via
ModelSpec.registered_model_name) has its serialized model artifact uploaded
to MLflow. The other baseline models only log params/metrics: their
artifacts are not needed downstream, and Random Forest's pickled artifact
was large enough to repeatedly fail the upload to Azure Blob storage over
this connection.

Design notes (SOLID):
  - Open/Closed: adding a new model means adding one ModelSpec to
    MODEL_SPECS; run() and train_and_log() never change. Likewise,
    run()/load_dataset() take an optional dataset_path so
    src/retrain_trigger.py can retrain on an augmented dataset without
    duplicating any training logic here.
  - Liskov Substitution: every ModelSpec produces an sklearn-compatible
    estimator (implements fit/predict), so train_and_log() can treat all
    three uniformly.
  - Dependency Inversion: train_and_log() depends on the ModelSpec
    abstraction, not on LinearRegression/RandomForest/LightGBM directly.

Run directly to execute the step-2 pipeline:
    python src/train.py
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import mlflow
import pandas as pd
from azure_config import get_azureml_mlflow_tracking_uri
from feature_schema import CATEGORICAL_COLS, FEATURE_COLS, TARGET_COL
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


@dataclass
class ModelSpec:
    name: str
    build_pipeline: Callable[[], Pipeline]
    prepare_features: Callable[[pd.DataFrame], pd.DataFrame]
    log_feature_importance: bool = False
    registered_model_name: str | None = None


def _onehot_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
        ],
        remainder="passthrough",
    )


def _as_onehot_ready(X: pd.DataFrame) -> pd.DataFrame:
    return X


def _as_lgbm_ready(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    for col in CATEGORICAL_COLS:
        X[col] = X[col].astype("category")
    return X


def _build_linreg_pipeline() -> Pipeline:
    return Pipeline(
        [("preprocess", _onehot_preprocessor()), ("model", LinearRegression())]
    )


def _build_rf_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("preprocess", _onehot_preprocessor()),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=100,
                    max_depth=12,
                    n_jobs=-1,
                    random_state=42,
                ),
            ),
        ]
    )


def _build_lgbm_pipeline() -> Pipeline:
    return Pipeline([("model", LGBMRegressor(random_state=42))])


MODEL_SPECS = [
    ModelSpec("linear_regression", _build_linreg_pipeline, _as_onehot_ready),
    ModelSpec("random_forest", _build_rf_pipeline, _as_onehot_ready),
    ModelSpec(
        "lightgbm",
        _build_lgbm_pipeline,
        _as_lgbm_ready,
        log_feature_importance=True,
        registered_model_name="seat-price-predictor",
    ),
]


def load_dataset(dataset_path: Path | None = None) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_parquet(dataset_path or PROCESSED_DIR / "clean_dataset.parquet")
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]
    return X, y


def train_and_log(
    spec: ModelSpec,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> dict:
    pipeline = spec.build_pipeline()
    X_train_ready = spec.prepare_features(X_train)
    X_test_ready = spec.prepare_features(X_test)

    with mlflow.start_run(run_name=spec.name):
        start = time.perf_counter()
        pipeline.fit(X_train_ready, y_train)
        training_time = time.perf_counter() - start

        preds = pipeline.predict(X_test_ready)
        mae = mean_absolute_error(y_test, preds)
        rmse = mean_squared_error(y_test, preds) ** 0.5
        r2 = r2_score(y_test, preds)

        mlflow.log_param("model", spec.name)
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("r2", r2)
        mlflow.log_metric("training_time_sec", training_time)

        if spec.log_feature_importance:
            model = pipeline.named_steps["model"]
            importances = pd.Series(
                model.feature_importances_, index=X_train_ready.columns
            ).sort_values(ascending=False)
            mlflow.log_text(importances.to_string(), "feature_importance.txt")
            mlflow.lightgbm.log_model(
                model, "model", registered_model_name=spec.registered_model_name
            )
        elif spec.registered_model_name:
            mlflow.sklearn.log_model(
                pipeline, "model", registered_model_name=spec.registered_model_name
            )

        return {
            "model": spec.name,
            "mae": mae,
            "rmse": rmse,
            "r2": r2,
            "training_time_sec": training_time,
        }


def run(dataset_path: Path | None = None) -> pd.DataFrame:
    mlflow.set_tracking_uri(get_azureml_mlflow_tracking_uri())
    mlflow.set_experiment("seat-price-baseline-comparison")

    X, y = load_dataset(dataset_path)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    results = [
        train_and_log(spec, X_train, X_test, y_train, y_test) for spec in MODEL_SPECS
    ]
    results_df = pd.DataFrame(results).sort_values("mae")
    print(results_df.to_string(index=False))
    return results_df


if __name__ == "__main__":
    run()
