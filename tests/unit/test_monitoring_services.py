"""Tests for the monitoring services."""

import pandas as pd
import pytest

from api.services import (
    ServiceError,
    build_anomaly_report,
    build_drift_report,
    load_processed,
)
from src.models.registry import load_current_metadata

ALLOWED_STATUS = {"stable", "warning", "drift", "no data"}


def _processed(tiny_cfg):
    return pd.read_csv(
        tiny_cfg["paths"]["processed_csv"],
        parse_dates=["timestamp"],
    )


def test_drift_report_uses_saved_reference(tiny_cfg, trained_summary):
    metadata = load_current_metadata(tiny_cfg["paths"]["model_dir"])
    report = build_drift_report(
        metadata,
        _processed(tiny_cfg),
        tiny_cfg["monitoring"],
    )

    assert report["overall_status"] in ALLOWED_STATUS
    assert len(report["features"]) == 15
    assert all(
        row["status"] in ALLOWED_STATUS
        for row in report["features"]
    )
    assert report["current_hours"] > 0
    assert report["reference_until"] == tiny_cfg["split"]["train_end"]


def test_drift_detects_a_real_shift_in_recent_data(
    tiny_cfg,
    trained_summary,
):
    metadata = load_current_metadata(tiny_cfg["paths"]["model_dir"])
    df = _processed(tiny_cfg).copy()

    cutoff = (
        df["timestamp"].max()
        - pd.Timedelta(days=tiny_cfg["monitoring"]["recent_window_days"])
    )

    df.loc[df["timestamp"] > cutoff, "PM10"] *= 10

    report = build_drift_report(
        metadata,
        df,
        tiny_cfg["monitoring"],
    )

    pm10 = next(
        row for row in report["features"]
        if row["feature"] == "PM10"
    )

    assert pm10["status"] == "drift"
    assert report["overall_status"] == "drift"


def test_drift_without_reference_raises_503(tiny_cfg):
    with pytest.raises(ServiceError) as info:
        build_drift_report(
            {},
            _processed(tiny_cfg),
            tiny_cfg["monitoring"],
        )

    assert info.value.status_code == 503


def test_anomaly_outlier_count_matches_processed_flags(tiny_cfg):
    df = _processed(tiny_cfg).copy()
    df.loc[[5, 10], "pm25_outlier_flag"] = 1

    expected = int((df["pm25_outlier_flag"] == 1).sum())

    report = build_anomaly_report(
        df,
        pd.DataFrame(),
        limit=5,
    )

    assert report["data_outliers"]["total_flagged_hours"] == expected == 2
    assert len(report["data_outliers"]["recent"]) <= 5
    assert report["prediction_alert_count"] == 0


def test_prediction_alerts_are_read_from_log():
    log = pd.DataFrame({
        "timestamp": pd.to_datetime([
            "2026-01-01 10:00",
            "2026-01-01 11:00",
        ]),
        "model_version": ["v2", "v2"],
        "prediction": [35.0, 80.0],
        "category": ["Moderate", "Unhealthy"],
        "alerts_count": [0, 2],
        "alerts": [
            "",
            "PM10 = 1900 is unusually high | NO2 = 9 is unusually low",
        ],
    })

    df = pd.DataFrame({
        "timestamp": pd.to_datetime(["2026-01-01"]),
        "PM2.5": [30.0],
        "pm25_outlier_flag": [0],
    })

    report = build_anomaly_report(df, log, limit=10)

    assert report["prediction_alert_count"] == 1

    alert = report["prediction_alerts"][0]

    assert alert["prediction"] == 80.0
    assert len(alert["alerts"]) == 2


def test_missing_processed_dataset_is_404(tmp_path):
    with pytest.raises(ServiceError) as info:
        load_processed(tmp_path / "missing.csv")

    assert info.value.status_code == 404