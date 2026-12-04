"""Schema, type and missing-value validation."""

from __future__ import annotations

from typing import Iterable

import pandas as pd


class DataValidationError(ValueError):
    """Raised when data does not meet the minimum quality requirements."""


def validate_schema(df: pd.DataFrame, required_columns: Iterable[str]) -> None:
    missing = [c for c in required_columns if c not in df.columns]
    if missing:
        raise DataValidationError(f"Missing required columns: {missing}")
    if df.empty:
        raise DataValidationError("Dataset is empty.")


def validate_missing(df: pd.DataFrame, columns: list[str], max_fraction: float) -> dict[str, float]:
    fractions = df[columns].isna().mean()
    too_sparse = fractions[fractions > max_fraction]
    if not too_sparse.empty:
        raise DataValidationError(
            f"Columns exceed the allowed missing fraction ({max_fraction}): {too_sparse.round(3).to_dict()}"
        )
    return {col: float(value) for col, value in fractions.items()}
