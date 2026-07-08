"""
Shared feature-column contract for the Seat Price Adjuster model.

Single source of truth for which columns feed the model and how they're
grouped, so training (train.py), synthetic generation (synthetic_gen.py),
and batch scoring (score.py) can't silently drift out of sync with each
other. Scoring code in particular should only need this lightweight module,
not train.py's scikit-learn/LightGBM training dependencies.
"""

from __future__ import annotations

TARGET_COL = "price"

CATEGORICAL_COLS = [
    "airline",
    "source_city",
    "departure_time",
    "stops",
    "arrival_time",
    "destination_city",
    "class",
]
NUMERIC_COLS = ["duration", "days_left"]
FEATURE_COLS = CATEGORICAL_COLS + NUMERIC_COLS
