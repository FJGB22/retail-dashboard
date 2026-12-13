"""Read the tables that scripts/export_tables.py wrote to data/."""

import json
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

TABLES = {
    "monthly_revenue": ["month", "revenue", "orders", "customers"],
    "rfm_segments": ["customer_id", "recency_days", "frequency", "monetary", "segment"],
    "cohort_retention": ["cohort_month", "month_number", "customers", "cohort_size", "retention"],
    "churn_scores": ["cutoff", "customer_id", "risk", "churned", "revenue_12m"],
    "weekly_units": ["week", "stock_code", "units"],
    "forecasts": ["week", "stock_code", "method", "actual", "forecast", "kind"],
    "products": ["stock_code", "description", "revenue_rank"],
}

DATE_COLUMNS = {"month", "cohort_month", "cutoff", "week"}


def load_table(name: str, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """One exported table, with its date columns as timestamps.

    Fails with a clear message when a file or column is missing, so an old export shows up as
    "run the export again" instead of a KeyError deep inside a chart.
    """
    path = data_dir / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run scripts/export_tables.py first.")
    df = pd.read_parquet(path)
    missing = [c for c in TABLES[name] if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name} has no column {missing}. Run the export again.")
    for col in DATE_COLUMNS & set(df.columns):
        df[col] = pd.to_datetime(df[col])
    return df


def load_meta(data_dir: Path = DATA_DIR) -> dict:
    return json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
