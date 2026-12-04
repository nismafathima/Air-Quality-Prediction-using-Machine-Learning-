"""Dashboard <-> FastAPI integration. The client is routed to the real app through TestClient."""

import pytest
import requests
from fastapi.testclient import TestClient

from api.main import create_app
from dashboard import api_client as api_module
from dashboard.api_client import APIClient, APIClientError
from tests.helpers import SAMPLE_PAYLOAD

BASE = "http://api.test"


@pytest.fixture
def routed_client(monkeypatch, tiny_cfg, trained_summary, tmp_path):
    app = create_app(model_dir=tiny_cfg["paths"]["model_dir"], log_path=tmp_path / "log.csv",
                     processed_csv=tiny_cfg["paths"]["processed_csv"])
    test_client = TestClient(app)

    def fake_request(method, url, timeout=None, **kwargs):
        return test_client.request(method, url[len(BASE):], json=kwargs.get("json"))

    monkeypatch.setattr(api_module.requests, "request", fake_request)
    return APIClient(base_url=BASE)


def test_health_and_model_info_through_client(routed_client):
    assert routed_client.health()["model_loaded"] is True
    assert len(routed_client.model_info()["features"]) == 15


def test_predict_through_client_returns_prediction(routed_client):
    result = routed_client.predict(SAMPLE_PAYLOAD)
    assert result["prediction_pm25"] >= 0
    assert result["pm25_category"]


def test_sample_request_round_trip_needs_no_manual_json(routed_client):
    sample = routed_client.sample_request()
    result = routed_client.predict(sample["payload"])
    assert "prediction_pm25" in result


def test_validation_error_becomes_readable_message(routed_client):
    with pytest.raises(APIClientError) as info:
        routed_client.predict({**SAMPLE_PAYLOAD, "PM10": -5})
    message = str(info.value)
    assert "422" in message and "PM10" in message


def test_connection_error_gives_clear_message(monkeypatch):
    def refused(method, url, timeout=None, **kwargs):
        raise requests.ConnectionError("refused")

    monkeypatch.setattr(api_module.requests, "request", refused)
    with pytest.raises(APIClientError, match="Cannot connect"):
        APIClient(base_url=BASE).health()


def test_timeout_gives_clear_message(monkeypatch):
    def slow(method, url, timeout=None, **kwargs):
        raise requests.Timeout("slow")

    monkeypatch.setattr(api_module.requests, "request", slow)
    with pytest.raises(APIClientError, match="did not respond in time"):
        APIClient(base_url=BASE).predict(SAMPLE_PAYLOAD)


def test_no_model_error_is_surfaced(monkeypatch, tmp_path):
    test_client = TestClient(create_app(model_dir=tmp_path / "none", log_path=tmp_path / "l.csv",
                                        processed_csv=tmp_path / "x.csv"))
    monkeypatch.setattr(api_module.requests, "request",
                        lambda method, url, timeout=None, **kw: test_client.request(
                            method, url[len(BASE):], json=kw.get("json")))
    with pytest.raises(APIClientError, match="503"):
        APIClient(base_url=BASE).predict(SAMPLE_PAYLOAD)


def test_dashboard_input_bounds_match_api_schema():
    from dashboard.common import FIELD_SPECS
    from api.schemas import PredictionRequest

    schema = PredictionRequest.model_json_schema()["properties"]
    assert set(FIELD_SPECS) == set(schema)
    for name, spec in FIELD_SPECS.items():
        assert schema[name]["minimum"] == spec["min"], name
        assert schema[name]["maximum"] == spec["max"], name


def test_row_to_payload_uses_integer_time_fields():
    from dashboard.common import row_to_payload
    row = {**SAMPLE_PAYLOAD, "hour": 8.0, "month": 1.0, "day_of_week": 2.0}
    payload = row_to_payload(row)
    assert isinstance(payload["hour"], int) and isinstance(payload["PM10"], float)
