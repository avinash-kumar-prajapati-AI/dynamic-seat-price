"""
Data preparation for the Seat Price Adjuster project.

Only Clean_Dataset.csv is used for modeling. business.csv and economy.csv
were evaluated and discarded (decision made 2026-07-08): although they cover
the same 30 routes as Clean_Dataset, they have no `days_left` column and no
way to derive one (no booking date is recorded, only flight date). Since
`days_left` is the core feature for a dynamic seat-pricing model, those two
files cannot support the target feature set and are not used as an
out-of-distribution holdout or for anything else in this pipeline.

Design notes (SOLID):
  - Single Responsibility: this module only loads and cleans the raw
    training data. It does not train models.
  - Small independently testable functions rather than one large script.

Run directly to execute the step-1 pipeline:
    python src/data_prep.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"


def load_clean_dataset(path: Path = RAW_DIR / "Clean_Dataset.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
    return df


def run() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    clean_df = load_clean_dataset()
    print(f"Loaded Clean_Dataset: {clean_df.shape[0]} rows, {clean_df.shape[1]} columns")

    out_path = PROCESSED_DIR / "clean_dataset.parquet"
    clean_df.to_parquet(out_path, index=False)
    print(f"Wrote cleaned Clean_Dataset to {out_path}")


if __name__ == "__main__":
    run()
