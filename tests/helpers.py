"""Synthetic data helpers so tests run without downloading the dataset."""

from __future__ import annotations

import numpy as np
import pandas as pd

SAMPLE_PAYLOAD = {
    "PM10": 80.0, "SO2": 12.0, "NO2": 40.0, "CO": 900.0, "O3": 45.0,
    "TEMP": 5.0, "PRES": 1015.0, "DEWP": -5.0, "RAIN": 0.0, "WSPM": 2.0,
    "hour": 8, "month": 1, "day_of_week": 2,
}


def make_clean_frame(days: int = 400, seed: int = 0) -> pd.DataFrame:
    """Hourly synthetic data with seasonal and daily structure, shaped like the clean dataset."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2013-03-01", periods=days * 24, freq="h")
    hour, month = idx.hour.to_numpy(), idx.month.to_numpy()
    wind = rng.gamma(2.0, 1.5, len(idx))
    seasonal = 60 + 25 * np.cos(2 * np.pi * (month - 1) / 12)
    pm25 = np.clip(seasonal + 8 * np.sin(2 * np.pi * hour / 24) - 6 * wind
                   + rng.normal(0, 8, len(idx)), 2, None)
    temp = 12 + 10 * np.sin(2 * np.pi * (month - 4) / 12) + rng.normal(0, 2, len(idx))
    return pd.DataFrame({
        "timestamp": idx,
        "PM2.5": pm25,
        "PM10": np.clip(pm25 * 1.4 + rng.normal(0, 5, len(idx)), 0, None),
        "SO2": rng.gamma(3, 3, len(idx)),
        "NO2": np.clip(pm25 * 0.8 + rng.normal(0, 5, len(idx)), 0, None),
        "CO": np.clip(pm25 * 12 + rng.normal(0, 50, len(idx)), 0, None),
        "O3": np.clip(80 - pm25 * 0.4 + rng.normal(0, 5, len(idx)), 0, None),
        "TEMP": temp,
        "PRES": 1010 - 0.5 * temp + rng.normal(0, 2, len(idx)),
        "DEWP": temp - 8 + rng.normal(0, 1, len(idx)),
        "RAIN": (rng.random(len(idx)) < 0.05).astype(float),
        "WSPM": wind,
        "hour": hour,
        "month": month,
        "day_of_week": idx.dayofweek.to_numpy(),
        "pm25_outlier_flag": 0,
    })


def to_raw(clean: pd.DataFrame) -> pd.DataFrame:
    """Convert a clean frame back into the raw CSV layout (year/month/day/hour columns)."""
    ts = clean["timestamp"]
    raw = pd.DataFrame({"year": ts.dt.year, "month": ts.dt.month, "day": ts.dt.day, "hour": ts.dt.hour})
    for col in ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "RAIN", "WSPM"]:
        raw[col] = clean[col].to_numpy()
    return raw
