
"""Cleaning pipeline: timestamps, duplicates, invalid readings and outlier flags."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.data.validate import validate_missing, validate_schema
from src.features.engineering import POLLUTANT_COLS, TARGET, WEATHER_COLS
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)

NUMERIC_COLS = [TARGET] + POLLUTANT_COLS + WEATHER_COLS


def clean_station_data(
    raw: pd.DataFrame,
    cfg: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean hourly station data without interpolating missing readings.

    Rules:
    - Invalid timestamps are removed.
    - Duplicate timestamps are removed (first occurrence kept).
    - Physically impossible readings are treated as missing.
    - Missing target and feature rows are removed.
    - PM2.5 outliers are flagged, not removed.
    """

    vcfg = cfg["validation"]

    validate_schema(raw, ["year", "month", "day", "hour"] + NUMERIC_COLS)

    report: dict[str, Any] = {"raw_rows": int(len(raw))}

    df = raw.copy()

    # Convert measurement columns to numeric values.
    coercion_failures: dict[str, int] = {}

    for col in NUMERIC_COLS:
        non_null_before = int(df[col].notna().sum())
        df[col] = pd.to_numeric(df[col], errors="coerce")
        coercion_failures[col] = (
            non_null_before - int(df[col].notna().sum())
        )

    report["non_numeric_values_coerced"] = coercion_failures

    # Create timestamps.
    df["timestamp"] = pd.to_datetime(
        dict(
            year=df["year"],
            month=df["month"],
            day=df["day"],
            hour=df["hour"],
        ),
        errors="coerce",
    )

    report["rows_with_invalid_timestamp"] = int(
        df["timestamp"].isna().sum()
    )

    df = df.dropna(subset=["timestamp"])

    # Remove duplicate timestamps.
    report["duplicate_timestamps_removed"] = int(
        df.duplicated("timestamp").sum()
    )

    df = (
        df.drop_duplicates("timestamp", keep="first")
        .set_index("timestamp")
        .sort_index()[NUMERIC_COLS]
    )

    # Reindex to a complete hourly timeline.
    full_index = pd.date_range(
        df.index.min(),
        df.index.max(),
        freq="h",
        name="timestamp",
    )

    report["gap_hours_added"] = int(len(full_index) - len(df))

    df = df.reindex(full_index)

    # Mark physically invalid readings as missing.
    invalid: dict[str, int] = {}

    for col, (low, high) in vcfg["physical_bounds"].items():
        if col not in df.columns:
            continue

        mask = df[col].notna() & (
            (df[col] < low) | (df[col] > high)
        )

        invalid[col] = int(mask.sum())
        df.loc[mask, col] = np.nan

    report["invalid_readings_set_to_missing"] = invalid

    # Check missing-value percentages before dropping rows.
    fractions = validate_missing(
        df,
        NUMERIC_COLS,
        vcfg["max_missing_fraction"],
    )

    report["missing_fraction_before_row_removal"] = {
        col: round(value, 4)
        for col, value in fractions.items()
    }

    # Do not interpolate: preserve real target measurements.
    report["interpolation_applied"] = False

    df = df.reset_index()

    # Extract calendar information.
    df["hour"] = df["timestamp"].dt.hour
    df["month"] = df["timestamp"].dt.month
    df["day_of_week"] = df["timestamp"].dt.dayofweek

    # Remove rows without a real PM2.5 target.
    before = len(df)

    df = df.dropna(subset=[TARGET])

    report["rows_dropped_target_missing"] = before - len(df)

    # Remove rows with missing input features.
    before = len(df)

    df = df.dropna(subset=POLLUTANT_COLS + WEATHER_COLS)

    report["rows_dropped_feature_missing"] = before - len(df)

    # Flag unusual PM2.5 values without deleting them.
    q1, q3 = df[TARGET].quantile([0.25, 0.75])

    iqr = q3 - q1
    multiplier = float(vcfg["outlier_iqr_multiplier"])

    upper = q3 + multiplier * iqr
    lower = q1 - multiplier * iqr

    df["pm25_outlier_flag"] = (
        (df[TARGET] > upper) | (df[TARGET] < lower)
    ).astype(int)

    report["pm25_outlier_flagged_rows"] = int(
        df["pm25_outlier_flag"].sum()
    )

    report["pm25_outlier_upper_fence"] = round(
        float(upper), 2
    )

    # Final report.
    df = df.reset_index(drop=True)

    report["final_rows"] = int(len(df))

    report["date_range"] = [
        str(df["timestamp"].min()),
        str(df["timestamp"].max()),
    ]

    logger.info(
        "Cleaning complete: %d rows kept of %d raw",
        len(df),
        report["raw_rows"],
    )

    return df, report
