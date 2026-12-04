import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from src.features.engineering import FEATURE_COLUMNS
from tests.helpers import SAMPLE_PAYLOAD


@pytest.fixture
def client(tiny_cfg, trained_summary, tmp_path):
    app = create_app(model_dir=tiny_cfg["paths"]["model_dir"],
                     log_path=tmp_path / "predictions.csv",
                     processed_csv=tiny_cfg["paths"]["processed_csv"])
    return TestClient(app)


def test_health_reports_loaded_model(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_version"].startswith("v")


def test_model_info_has_features_and_metrics(client):
    response = client.get("/model-info")
    assert response.status_code == 200
    body = response.json()
    assert body["features"] == FEATURE_COLUMNS
    assert {"MAE", "RMSE", "R2"} <= set(body["test_metrics"])
    assert body["target"] == "PM2.5"


def test_predict_returns_explained_prediction_and_logs_it(client, tmp_path):
    response = client.post("/predict", json=SAMPLE_PAYLOAD)
    assert response.status_code == 200
    body = response.json()
    assert body["prediction_pm25"] >= 0
    assert body["unit"] == "µg/m³"
    assert body["pm25_category"]
    assert "µg/m³" in body["explanation"]
    assert pd.read_csv(tmp_path / "predictions.csv").shape[0] == 1


def test_out_of_range_value_returns_422(client):
    response = client.post("/predict", json={**SAMPLE_PAYLOAD, "PM10": -5})
    assert response.status_code == 422
    assert "PM10" in str(response.json()["detail"])


def test_invalid_hour_returns_422(client):
    assert client.post("/predict", json={**SAMPLE_PAYLOAD, "hour": 24}).status_code == 422


def test_unknown_field_returns_422(client):
    assert client.post("/predict", json={**SAMPLE_PAYLOAD, "bogus": 1}).status_code == 422


def test_missing_field_returns_422(client):
    payload = {k: v for k, v in SAMPLE_PAYLOAD.items() if k != "WSPM"}
    assert client.post("/predict", json=payload).status_code == 422


def test_sample_request_is_generated_from_data_and_accepted(client):
    sample = client.get("/sample-request")
    assert sample.status_code == 200
    body = sample.json()
    assert set(body["payload"]) == set(SAMPLE_PAYLOAD)
    assert client.post("/predict", json=body["payload"]).status_code == 200


def test_api_without_model_degrades_gracefully(tmp_path):
    app = create_app(model_dir=tmp_path / "none", log_path=tmp_path / "log.csv",
                     processed_csv=tmp_path / "missing.csv")
    client = TestClient(app)
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["model_loaded"] is False
    assert health.json()["status"] == "degraded"
    assert client.post("/predict", json=SAMPLE_PAYLOAD).status_code == 503
    assert client.get("/model-info").status_code == 503
    assert client.get("/sample-request").status_code == 404
