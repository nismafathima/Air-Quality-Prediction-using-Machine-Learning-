"""Data drift (Population Stability Index), unusual-input alerts and prediction logging."""

from __future__ import annotations

import csv
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)
EPS = 1e-6
PREDICTION_LOG_COLUMNS = ["timestamp", "model_version", "prediction", "category",
                          "alerts_count", "alerts", "inputs_json"]
_log_lock = threading.Lock()


def _bin_counts(values, edges) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    n_bins = len(edges) - 1
    idx = np.digitize(values, edges[1:-1])
    return np.bincount(idx, minlength=n_bins)[:n_bins]


def reference_profile(df: pd.DataFrame, features: list[str], bins: int = 10) -> dict[str, dict[str, Any]]:
    """Summarise training-data distributions used later as the drift reference."""
    profile: dict[str, dict[str, Any]] = {}
    for col in features:
        s = pd.to_numeric(df[col], errors="coerce").dropna().astype(float)
        if s.empty:
            raise ValueError(f"No valid reference values for feature {col}.")
        edges = np.unique(np.quantile(s, np.linspace(0, 1, bins + 1)))
        if len(edges) < 2:
            edges = np.array([s.min() - 0.5, s.max() + 0.5])
        counts = _bin_counts(s.to_numpy(), edges)
        std = float(s.std(ddof=0))
        profile[col] = {
            "edges": edges.tolist(),
            "proportions": (counts / counts.sum()).tolist(),
            "mean": float(s.mean()),
            "std": std if std > 1e-9 else 1.0,
            "min": float(s.min()),
            "max": float(s.max()),
        }
    return profile


def population_stability_index(expected_props, values, edges) -> float:
    counts = _bin_counts(values, np.asarray(edges, dtype=float))
    total = counts.sum()
    if total == 0:
        return float("nan")
    actual = np.clip(counts / total, EPS, None)
    expected = np.clip(np.asarray(expected_props, dtype=float), EPS, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def drift_report(profile: dict[str, dict[str, Any]], current: pd.DataFrame, features: list[str],
                 warning: float = 0.1, drift: float = 0.2) -> pd.DataFrame:
    rows = []
    for col in features:
        if col not in profile or col not in current.columns:
            continue
        ref = profile[col]
        values = pd.to_numeric(current[col], errors="coerce")
        psi = population_stability_index(ref["proportions"], values.to_numpy(), ref["edges"])
        if np.isnan(psi):
            status = "no data"
        elif psi >= drift:
            status = "drift"
        elif psi >= warning:
            status = "warning"
        else:
            status = "stable"
        rows.append({
            "feature": col,
            "psi": round(psi, 4) if not np.isnan(psi) else None,
            "status": status,
            "reference_mean": round(ref["mean"], 3),
            "current_mean": round(float(values.mean()), 3),
            "mean_shift_in_std": round((float(values.mean()) - ref["mean"]) / ref["std"], 3),
        })
    return pd.DataFrame(rows)


def unusual_input_alerts(values: dict[str, Any], profile: dict[str, dict[str, Any]],
                         z_threshold: float = 4.0, features: list[str] | None = None) -> list[str]:
    alerts = []
    for col in features or list(profile):
        if col not in values or col not in profile:
            continue
        v = float(values[col])
        z = (v - profile[col]["mean"]) / profile[col]["std"]
        if abs(z) >= z_threshold:
            direction = "high" if z > 0 else "low"
            alerts.append(f"{col} = {v:g} is unusually {direction} compared with the training data (z = {z:.1f})")
    return alerts


def log_prediction(path: str | Path, record: dict[str, Any]) -> None:
    """Append one prediction to a CSV log. Logging failures never break a prediction."""
    path = Path(path)
    try:
        with _log_lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            write_header = not path.exists() or path.stat().st_size == 0
            with path.open("a", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=PREDICTION_LOG_COLUMNS)
                if write_header:
                    writer.writeheader()
                writer.writerow({k: record.get(k, "") for k in PREDICTION_LOG_COLUMNS})
    except OSError as exc:
        logger.warning("Could not write prediction log %s: %s", path, exc)


def read_prediction_log(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=PREDICTION_LOG_COLUMNS)
    return pd.read_csv(path, parse_dates=["timestamp"])
