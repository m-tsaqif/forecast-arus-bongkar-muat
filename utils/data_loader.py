"""Data loading, cleaning, and time-index construction utilities."""

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

from utils.config import DATA_PATH, EXOG_COLS, TARGET_COLS


def load_dataset(filepath: Path = DATA_PATH) -> pd.DataFrame:
    """Load dataset.csv, clean numeric strings, and index by monthly timestamps.

    Parameters
    ----------
    filepath : Path
        Path to the raw CSV dataset.

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame with monthly DatetimeIndex (freq='MS') and float columns.
    """
    df = pd.read_csv(filepath)

    # Validate required columns
    required = ["Tahun", "Bulan"] + TARGET_COLS + EXOG_COLS
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in dataset: {missing}")

    # Clean thousands comma separators and cast numeric columns to float
    numeric_cols = TARGET_COLS + EXOG_COLS
    for col in numeric_cols:
        if df[col].dtype == object or str(df[col].dtype) == "str":
            df[col] = (
                df[col]
                .astype(str)
                .str.replace(",", "", regex=False)
                .str.strip()
                .astype(float)
            )
        else:
            df[col] = df[col].astype(float)

    # Construct DatetimeIndex at Month Start
    df["Date"] = pd.to_datetime(
        dict(year=df["Tahun"].astype(int), month=df["Bulan"].astype(int), day=1)
    )
    df = df.sort_values("Date").set_index("Date")
    df = df.asfreq("MS")

    if df[numeric_cols].isna().any().any():
        na_counts = df[numeric_cols].isna().sum()
        raise ValueError(f"Missing values detected after frequency alignment:\n{na_counts[na_counts > 0]}")

    return df[numeric_cols]


def compute_descriptive_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Compute descriptive statistics and CAGR for all series in the dataset."""
    rows = []
    n = len(df)
    years = (n - 1) / 12.0
    for col in df.columns:
        s = df[col]
        cagr_pct = ((s.iloc[-1] / s.iloc[0]) ** (1.0 / years) - 1.0) * 100.0
        rows.append(
            {
                "Series": col,
                "Role": "Exogenous" if col in EXOG_COLS else "Target",
                "N": n,
                "Mean": s.mean(),
                "Std": s.std(ddof=1),
                "CV_Pct": (s.std(ddof=1) / s.mean()) * 100.0,
                "Min": s.min(),
                "Median": s.median(),
                "Max": s.max(),
                "Skewness": s.skew(),
                "CAGR_Pct_Yr": cagr_pct,
                "Start_2021_01": s.iloc[0],
                "End_2025_12": s.iloc[-1],
            }
        )
    return pd.DataFrame(rows)


def build_future_index(last_date: pd.Timestamp, horizon: int) -> pd.DatetimeIndex:
    """Build a monthly DatetimeIndex starting one month after last_date."""
    start_date = last_date + pd.DateOffset(months=1)
    return pd.date_range(start=start_date, periods=horizon, freq="MS")


def train_test_split_ts(
    df: pd.DataFrame, holdout: int
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split time-series DataFrame chronologically into train and holdout test sets."""
    return df.iloc[:-holdout].copy(), df.iloc[-holdout:].copy()
