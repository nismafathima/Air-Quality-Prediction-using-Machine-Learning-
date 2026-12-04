"""HTTP client used by the Streamlit dashboard."""

from __future__ import annotations

import os
from typing import Any

import requests

DEFAULT_BASE_URL = "http://127.0.0.1:8000"


class APIClientError(Exception):
    """User-friendly API error."""


def _error_detail(response: requests.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return response.text[:200]

    detail = body.get("detail", body)

    if isinstance(detail, list):
        messages = []
        for item in detail:
            loc = item.get("loc", [])
            field = loc[-1] if loc else "input"
            messages.append(f"{field}: {item.get('msg', 'invalid value')}")
        return "; ".join(messages)

    return str(detail)


class APIClient:
    def __init__(
        self,
        base_url: str | None = None,
        timeout: float = 10.0,
    ) -> None:
        self.base_url = (
            base_url or os.getenv("API_BASE_URL", DEFAULT_BASE_URL)
        ).rstrip("/")
        self.timeout = timeout

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        url = f"{self.base_url}{path}"

        try:
            response = requests.request(
                method,
                url,
                timeout=self.timeout,
                **kwargs,
            )
        except requests.ConnectionError as exc:
            raise APIClientError(
                f"Cannot connect to the prediction API at {self.base_url}. "
                "Start it with: "
                "python -m uvicorn api.main:app --host 127.0.0.1 --port 8000"
            ) from exc
        except requests.Timeout as exc:
            raise APIClientError(
                "The prediction API did not respond in time. Please try again."
            ) from exc
        except requests.RequestException as exc:
            raise APIClientError(
                f"Request to the prediction API failed: {exc}"
            ) from exc

        if response.status_code >= 400:
            raise APIClientError(
                f"The API returned an error ({response.status_code}): "
                f"{_error_detail(response)}"
            )

        try:
            return response.json()
        except ValueError as exc:
            raise APIClientError(
                "The API returned a response that is not valid JSON."
            ) from exc

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health")

    def model_info(self) -> dict[str, Any]:
        return self._request("GET", "/model-info")

    def sample_request(self) -> dict[str, Any]:
        return self._request("GET", "/sample-request")

    def predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "/predict", json=payload)

    def drift(self) -> dict[str, Any]:
        return self._request("GET", "/monitor/drift")

    def anomalies(self, limit: int = 20) -> dict[str, Any]:
        return self._request(
            "GET",
            f"/anomalies?limit={int(limit)}",
        )