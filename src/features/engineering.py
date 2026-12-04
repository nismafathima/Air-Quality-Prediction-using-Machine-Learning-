"""Feature engineering shared by training and the inference path.

Both training and the FastAPI prediction endpoint call ``build_features`` so the
model always receives identical feature definitions.

Note: the model is a nowcast. It estimates PM2.5 from pollutant and weather
measurements taken at the same hour; it does not forecast future hours.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TARGET = "PM2.5"
POLLUTANT_COLS = ["PM10", "SO2", "NO2", "CO", "O3"]
WEATHER_COLS = ["TEMP", "PRES", "DEWP", "RAIN", "WSPM"]
TIME_COLS = ["hour_sin", "hour_cos", "month_sin", "month_cos", "is_weekend"]
FEATURE_COLUMNS = POLLUTANT_COLS + WEATHER_COLS + TIME_COLS
RAW_INPUT_COLUMNS = POLLUTANT_COLS + WEATHER_COLS + ["hour", "month", "day_of_week"]


def add_time_columns(df: pd.DataFrame, ts_col: str = "timestamp") -> pd.DataFrame:
    """Add hour, month and day_of_week columns derived from a timestamp column."""
    out = df.copy()
    ts = pd.to_datetime(out[ts_col])
    out["hour"] = ts.dt.hour
    out["month"] = ts.dt.month
    out["day_of_week"] = ts.dt.dayofweek
    return out


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return the model feature matrix (columns in FEATURE_COLUMNS order)."""
    missing = [c for c in RAW_INPUT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing input columns for feature engineering: {missing}")
    out = pd.DataFrame(index=df.index)
    for col in POLLUTANT_COLS + WEATHER_COLS:
        out[col] = df[col].astype(float)
    out["hour_sin"] = np.sin(2 * np.pi * df["hour"].astype(float) / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * df["hour"].astype(float) / 24.0)
    out["month_sin"] = np.sin(2 * np.pi * df["month"].astype(float) / 12.0)
    out["month_cos"] = np.cos(2 * np.pi * df["month"].astype(float) / 12.0)
    out["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    return out[FEATURE_COLUMNS]


def make_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    return build_features(df), df[TARGET].astype(float)
