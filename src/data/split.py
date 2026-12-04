"""Chronological train / validation / test split (no shuffling, no leakage)."""

from __future__ import annotations

import pandas as pd


def time_split(df: pd.DataFrame, train_end: str, val_end: str,
               ts_col: str = "timestamp") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ts = pd.to_datetime(df[ts_col])
    train_end_ts, val_end_ts = pd.Timestamp(train_end), pd.Timestamp(val_end)
    if val_end_ts <= train_end_ts:
        raise ValueError("val_end must be later than train_end.")
    train = df[ts <= train_end_ts]
    val = df[(ts > train_end_ts) & (ts <= val_end_ts)]
    test = df[ts > val_end_ts]
    for name, part in (("train", train), ("validation", val), ("test", test)):
        if part.empty:
            raise ValueError(f"The {name} split is empty. Check split dates against the data range.")
    return train, val, test
