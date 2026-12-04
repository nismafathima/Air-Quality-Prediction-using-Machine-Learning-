
"""FastAPI tests for /monitor/drift and /anomalies, plus dashboard client methods."""

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from dashboard import api_client as api_module
from dashboard.api_client import APIClient, APIClientError
from tests.helpers import SAMPLE_PAYLOAD

BASE = "http://api.test"
ALLOWED_STATUS = {"stable", "warning", "drift", "no data"}


@pytest.fixture
def paths(tiny_cfg, trained_summary, tmp_path):
    return {
        "model_dir": tiny_cfg["paths"]["model_dir"],
        "processed": tiny_cfg["paths"]["processed_csv"],
        "log": tmp_path / "predictions.csv",
        "cfg": tiny_cfg,
    }


@pytest.fixture
def client(paths):
    app = create_app(
        model_dir=paths["model_dir"],
        log_path=paths["log"],
        processed_csv=paths["processed"],
    )
    return TestClient(app)


def test_drift_endpoint_returns_real_results(client, paths):
    response = client.get("/monitor/drift")
    assert response.status_code == 200

    body = response.json()
    assert body["overall_status"] in ALLOWED_STATUS
    assert body["model_version"].startswith("v")
    assert len(body["features"]) == 15
    assert body["reference_until"] == paths["cfg"]["split"]["train_end"]
    assert all(row["status"] in ALLOWED_STATUS for row in body["features"])


def test_drift_without_processed_data_returns_404(paths, tmp_path):
    app = create_app(
        model_dir=paths["model_dir"],
        log_path=tmp_path / "l.csv",
        processed_csv=tmp_path / "missing.csv",
    )
    assert TestClient(app).get("/monitor/drift").status_code == 404


def test_drift_without_model_returns_503(tmp_path):
    app = create_app(
        model_dir=tmp_path / "none",
        log_path=tmp_path / "l.csv",
        processed_csv=tmp_path / "missing.csv",
    )
    assert TestClient(app).get("/monitor/drift").status_code == 503


def test_anomalies_count_matches_processed_file(client, paths):
    expected = int(
        (pd.read_csv(paths["processed"])["pm25_outlier_flag"] == 1).sum()
    )
    body = client.get("/anomalies").json()
    assert body["data_outliers"]["total_flagged_hours"] == expected


def test_extreme_prediction_input_appears_in_anomalies(client):
    response = client.post(
        "/predict",
        json={**SAMPLE_PAYLOAD, "PM10": 1900.0},
    )
    assert response.status_code == 200

    body = client.get("/anomalies").json()
    assert body["prediction_alert_count"] >= 1
    assert any(
        "PM10" in " ".join(alert["alerts"])
        for alert in body["prediction_alerts"]
    )


@pytest.mark.parametrize(
    "query",
    ["limit=0", "limit=201", "window_days=0"],
)
def test_anomaly_query_validation(client, query):
    assert client.get(f"/anomalies?{query}").status_code == 422


@pytest.fixture
def routed(monkeypatch, client):
    def fake_request(method, url, timeout=None, **kwargs):
        return client.request(
            method,
            url[len(BASE):],
            json=kwargs.get("json"),
        )

    monkeypatch.setattr(api_module.requests, "request", fake_request)
    return APIClient(base_url=BASE)


def test_dashboard_client_drift_and_anomalies(routed):
    drift = routed.drift()
    assert drift["overall_status"] in ALLOWED_STATUS

    anomalies = routed.anomalies(limit=5)
    assert "data_outliers" in anomalies
    assert "prediction_alert_count" in anomalies


def test_dashboard_client_reports_api_down_clearly(monkeypatch):
    import requests

    def refused(method, url, timeout=None, **kwargs):
        raise requests.ConnectionError("refused")

    monkeypatch.setattr(api_module.requests, "request", refused)

    with pytest.raises(APIClientError, match="Cannot connect"):
        APIClient(base_url=BASE).drift()
