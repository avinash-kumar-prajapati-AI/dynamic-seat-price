"""
Synthetic data generator for the Seat Price Adjuster project.

Generates daily batches of flight feature rows for batch-scoring simulation,
plus a lagged "actuals" file per batch containing the ground-truth price.
Ground truth is NOT independent random noise: it is the registered
seat-price-predictor model's own prediction for that row, plus injected
noise (GeneratorConfig.price_noise_std) - so a well-calibrated model scores
close to its own ground truth, and only the injected noise plus any concept
drift explain the gap.

A regime shift kicks in at simulated week 4 (day index 22): a second
GeneratorConfig, with wider noise and a different stop-distribution, is used
for all subsequent days, producing detectable drift for src/drift_monitor.py
to pick up later.

Feature distributions are fit empirically from Clean_Dataset
(data/processed/clean_dataset.parquet):
  - source_city/destination_city are sampled jointly as a route pair, so
    only real routes are generated.
  - airline, departure_time, arrival_time, class are sampled from their
    marginal empirical distributions.
  - stops uses the empirical distribution unless GeneratorConfig.stop_distribution
    overrides it.
  - duration is sampled from its empirical distribution (not conditioned on
    route/stops - see limitation note at the bottom of this file).
  - days_left is sampled from the empirical distribution, reweighted by
    GeneratorConfig.days_left_skew (0 = no reweighting; positive biases
    toward larger days_left, negative biases toward last-minute bookings).

Design notes (SOLID):
  - Single Responsibility: this module only generates synthetic batches. It
    loads the registered model purely to produce a ground-truth price; it
    does not do batch-endpoint scoring (src/score.py) or drift analysis
    (src/drift_monitor.py).
  - Open/Closed: the regime shift is expressed as a second GeneratorConfig
    value plus a date boundary, not a code branch inside generate_batch() -
    adding a third regime means adding a third config, not new logic.

Each output row carries a `row_id` (date + index) so drift_monitor.py can
join a day's predictions_input file against its later-arriving actuals file.

Run directly to execute the step-4 pipeline:
    python src/synthetic_gen.py

Limitation: duration is sampled independently of route/stops rather than
conditionally, since Clean_Dataset does not have enough samples per exact
(route, stops) combination to fit a reliable conditional distribution for
all 30 routes. This is acceptable for driving inference simulation and
drift detection; it is not intended as a realistic flight-duration model.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient

from azure_config import get_azureml_mlflow_tracking_uri
from feature_schema import CATEGORICAL_COLS, FEATURE_COLS
from train import PROCESSED_DIR

SYNTHETIC_DIR = Path(__file__).resolve().parent.parent / "data" / "synthetic"
REGISTERED_MODEL_NAME = "seat-price-predictor"
REGIME_SHIFT_DAY = 22
ACTUALS_LAG_DAYS = 2


@dataclass
class GeneratorConfig:
    batch_size: int = 200
    price_noise_std: float = 300.0
    stop_distribution: dict[str, float] | None = None
    days_left_skew: float = 0.0


BASE_CONFIG = GeneratorConfig()
SHIFTED_CONFIG = GeneratorConfig(
    price_noise_std=1200.0,
    stop_distribution={"zero": 0.2, "one": 0.5, "two_or_more": 0.3},
    days_left_skew=-2.0,
)


@dataclass
class FittedDistributions:
    route_pairs: pd.DataFrame
    airline: pd.Series
    departure_time: pd.Series
    arrival_time: pd.Series
    klass: pd.Series
    stops: pd.Series
    duration: np.ndarray
    days_left: np.ndarray
    categories: dict[str, list]


def fit_distributions(df: pd.DataFrame) -> FittedDistributions:
    route_counts = (
        df.groupby(["source_city", "destination_city"]).size().reset_index(name="count")
    )
    route_counts["weight"] = route_counts["count"] / route_counts["count"].sum()

    categories = {col: sorted(df[col].unique().tolist()) for col in CATEGORICAL_COLS}

    return FittedDistributions(
        route_pairs=route_counts,
        airline=df["airline"].value_counts(normalize=True),
        departure_time=df["departure_time"].value_counts(normalize=True),
        arrival_time=df["arrival_time"].value_counts(normalize=True),
        klass=df["class"].value_counts(normalize=True),
        stops=df["stops"].value_counts(normalize=True),
        duration=df["duration"].to_numpy(),
        days_left=df["days_left"].to_numpy(),
        categories=categories,
    )


def _sample_categorical(probs: pd.Series, n: int, rng: np.random.Generator) -> np.ndarray:
    return rng.choice(probs.index.to_numpy(), size=n, p=probs.to_numpy())


def _sample_days_left(
    values: np.ndarray, skew: float, n: int, rng: np.random.Generator
) -> np.ndarray:
    if skew == 0:
        return rng.choice(values, size=n)
    weights = values.astype(float) ** skew
    weights = weights / weights.sum()
    return rng.choice(values, size=n, p=weights)


def generate_batch(
    dists: FittedDistributions, config: GeneratorConfig, rng: np.random.Generator
) -> pd.DataFrame:
    n = config.batch_size
    routes = dists.route_pairs.sample(n=n, replace=True, weights="weight", random_state=rng)
    routes = routes.reset_index(drop=True)

    stops_probs = (
        pd.Series(config.stop_distribution) if config.stop_distribution else dists.stops
    )

    batch = pd.DataFrame(
        {
            "source_city": routes["source_city"],
            "destination_city": routes["destination_city"],
            "airline": _sample_categorical(dists.airline, n, rng),
            "departure_time": _sample_categorical(dists.departure_time, n, rng),
            "arrival_time": _sample_categorical(dists.arrival_time, n, rng),
            "class": _sample_categorical(dists.klass, n, rng),
            "stops": _sample_categorical(stops_probs, n, rng),
            "duration": rng.choice(dists.duration, size=n),
            "days_left": _sample_days_left(dists.days_left, config.days_left_skew, n, rng),
        }
    )

    for col in CATEGORICAL_COLS:
        batch[col] = pd.Categorical(batch[col], categories=dists.categories[col])

    return batch[FEATURE_COLS]


def load_registered_model():
    client = MlflowClient()
    versions = client.search_model_versions(f"name='{REGISTERED_MODEL_NAME}'")
    latest = max(versions, key=lambda v: int(v.version))
    return mlflow.pyfunc.load_model(f"models:/{REGISTERED_MODEL_NAME}/{latest.version}")


def score_with_noise(
    model, batch: pd.DataFrame, price_noise_std: float, rng: np.random.Generator
) -> np.ndarray:
    base_price = model.predict(batch)
    noise = rng.normal(loc=0.0, scale=price_noise_std, size=len(batch))
    return np.clip(base_price + noise, a_min=0, a_max=None)


def run(n_days: int = 28, start: date | None = None, seed: int = 42) -> None:
    SYNTHETIC_DIR.mkdir(parents=True, exist_ok=True)
    start = start or date.today()
    rng = np.random.default_rng(seed)

    mlflow.set_tracking_uri(get_azureml_mlflow_tracking_uri())
    model = load_registered_model()

    clean_df = pd.read_parquet(PROCESSED_DIR / "clean_dataset.parquet")
    dists = fit_distributions(clean_df)

    for day_offset in range(n_days):
        batch_date = start + timedelta(days=day_offset)
        config = BASE_CONFIG if day_offset < REGIME_SHIFT_DAY else SHIFTED_CONFIG

        batch = generate_batch(dists, config, rng)
        batch.insert(0, "row_id", [f"{batch_date.isoformat()}_{i}" for i in range(len(batch))])

        input_path = SYNTHETIC_DIR / f"{batch_date.isoformat()}_predictions_input.csv"
        batch.to_csv(input_path, index=False)

        actual_price = score_with_noise(model, batch[FEATURE_COLS], config.price_noise_std, rng)
        actuals = pd.DataFrame(
            {
                "row_id": batch["row_id"],
                "batch_date": batch_date.isoformat(),
                "actual_price": actual_price,
            }
        )
        actuals_date = batch_date + timedelta(days=ACTUALS_LAG_DAYS)
        actuals_path = SYNTHETIC_DIR / f"{actuals_date.isoformat()}_actuals.csv"
        actuals.to_csv(actuals_path, index=False)

    print(f"Wrote {n_days} days of synthetic batches to {SYNTHETIC_DIR}")


if __name__ == "__main__":
    run()
