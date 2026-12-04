"""Monitoring logic used by the FastAPI endpoints."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.features.engineering import FEATURE_COLUMNS, build_features
from src.monitoring.drift import drift_report


class ServiceError(Exception):
    def __init__(self, message: str, status_code: int = 503) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


_processed_cache: dict[str, tuple[float, pd.DataFrame]] = {}
STATUS_RANK = {"stable": 0, "no data": 1, "warning": 2, "drift": 3}


def load_processed(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise ServiceError(
            "Processed dataset not found. Run: python -m scripts.run_pipeline",
            404,
        )

    key, mtime = str(path), path.stat().st_mtime
    cached = _processed_cache.get(key)

    if cached and cached[0] == mtime:
        return cached[1]

    try:
        df = pd.read_csv(path, parse_dates=["timestamp"])
    except (OSError, ValueError) as exc:
        raise ServiceError(
            "The processed dataset could not be read. Re-run the training pipeline.",
            500,
        ) from exc

    _processed_cache[key] = (mtime, df)
    return df


def _json_safe(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, float) and pd.isna(value):
        return None
    if hasattr(value, "isoformat"):
        return value.isoformat()
    if hasattr(value, "item"):
        return value.item()
    return value


def _overall_status(statuses: list[str]) -> str:
    if not statuses:
        return "no data"
    return max(statuses, key=lambda s: STATUS_RANK.get(s, 1))


def build_drift_report(
    metadata: dict[str, Any],
    df: pd.DataFrame,
    monitoring_cfg: dict[str, Any],
) -> dict[str, Any]:

    profile = metadata.get("feature_profile")
    if not profile:
        raise ServiceError(
            "The current model has no drift reference. Re-run the training pipeline.",
            503,
        )

    window_days = int(monitoring_cfg["recent_window_days"])
    latest = df["timestamp"].max()
    cutoff = latest - pd.Timedelta(days=window_days)
    recent = df[df["timestamp"] > cutoff]

    if recent.empty:
        raise ServiceError("No data in the recent monitoring window.", 404)

    warning = float(monitoring_cfg["psi_warning_threshold"])
    drift = float(monitoring_cfg["psi_drift_threshold"])

    report = drift_report(
        profile,
        build_features(recent),
        FEATURE_COLUMNS,
        warning=warning,
        drift=drift,
    )

    rows = [
        {k: _json_safe(v) for k, v in row.items()}
        for row in report.to_dict(orient="records")
    ]

    return {
        "overall_status": _overall_status(report["status"].tolist()),
        "psi_warning_threshold": warning,
        "psi_drift_threshold": drift,
        "reference_until": str(
            metadata.get("split_dates", {}).get("train_end", "unknown")
        ),
        "current_from": cutoff.isoformat(),
        "current_to": latest.isoformat(),
        "current_hours": int(len(recent)),
        "features": rows,
    }


def build_anomaly_report(
    df: pd.DataFrame,
    log_df: pd.DataFrame,
    limit: int = 20,
    window_days: int = 90,
) -> dict[str, Any]:

    latest = df["timestamp"].max()
    cutoff = latest - pd.Timedelta(days=window_days)

    if "pm25_outlier_flag" in df.columns:
        flagged = df[df["pm25_outlier_flag"] == 1]
    else:
        flagged = df.iloc[0:0]

    recent_flagged = flagged[
        flagged["timestamp"] > cutoff
    ].sort_values("timestamp", ascending=False)

    outlier_rows = [
        {
            "timestamp": _json_safe(row["timestamp"]),
            "pm25": float(row["PM2.5"]),
        }
        for _, row in recent_flagged.head(limit).iterrows()
    ]

    if log_df.empty or "alerts_count" not in log_df.columns:
        alert_df = log_df.iloc[0:0]
    else:
        alert_df = log_df[
            log_df["alerts_count"] > 0
        ].sort_values("timestamp", ascending=False)

    alert_rows = []

    for _, row in alert_df.head(limit).iterrows():
        text = "" if pd.isna(row.get("alerts")) else str(row["alerts"])

        alert_rows.append({
            "timestamp": _json_safe(row["timestamp"]),
            "model_version": _json_safe(row.get("model_version")),
            "prediction": float(row["prediction"]),
            "alerts": [
                part.strip()
                for part in text.split("|")
                if part.strip()
            ],
        })

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "prediction_log_rows": int(len(log_df)),
        "prediction_alert_count": int(len(alert_df)),
        "prediction_alerts": alert_rows,
        "data_outliers": {
            "window_days": window_days,
            "total_flagged_hours": int(len(flagged)),
            "flagged_hours_in_window": int(len(recent_flagged)),
            "recent": outlier_rows,
        },
    }