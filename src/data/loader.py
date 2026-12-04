"""Load the raw per-station CSV files and check they are readable and complete."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data.download import station_files
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)
REQUIRED_HEADER = ["year", "month", "day", "hour", "PM2.5"]


class DatasetFileError(ValueError):
    """A dataset file is corrupted, empty or not in the expected format."""


def read_station_file(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    try:
        df = pd.read_csv(path)  # 'NA' strings in the UCI files become missing values automatically
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
        raise DatasetFileError(f"{path.name} is corrupted or is not a CSV file: {exc}") from exc
    missing = [c for c in REQUIRED_HEADER if c not in df.columns]
    if missing:
        raise DatasetFileError(f"{path.name} is missing expected columns: {missing}")
    if df.empty:
        raise DatasetFileError(f"{path.name} contains no rows.")
    return df


def load_station_csv(raw_dir: str | Path, station: str) -> pd.DataFrame:
    files = station_files(raw_dir, station)
    if not files:
        raise FileNotFoundError(
            f"No CSV files for station '{station}' under {raw_dir}. Run: python -m scripts.download_data --force")
    df = pd.concat((read_station_file(f) for f in files), ignore_index=True)
    logger.info("Loaded %d raw rows from %d file(s) for station %s", len(df), len(files), station)
    return df
