"""Simple API smoke test against a running server.

Usage (API must be running):  python -m scripts.api_test
"""

from __future__ import annotations

import os
import sys

import requests

BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
results: list[bool] = []


def check(name: str, passed: bool, detail: str = "") -> None:
    results.append(passed)
    print(f"[{'PASS' if passed else 'FAIL'}] {name}{' - ' + detail if detail else ''}")


def main() -> int:
    try:
        health = requests.get(f"{BASE_URL}/health", timeout=5)
    except requests.ConnectionError:
        print(f"Cannot reach {BASE_URL}. Start the API first.")
        return 1

    check("GET /health returns 200", health.status_code == 200, f"status={health.status_code}")
    body = health.json()
    check("Model is loaded", body.get("model_loaded") is True, body.get("model_error") or "")

    info = requests.get(f"{BASE_URL}/model-info", timeout=5)
    check("GET /model-info returns 200", info.status_code == 200)
    if info.ok:
        print(f"       model={info.json().get('model_name')} version={info.json().get('model_version')}")

    sample = requests.get(f"{BASE_URL}/sample-request", timeout=10)
    check("GET /sample-request returns 200", sample.status_code == 200, f"status={sample.status_code}")
    if sample.ok:
        payload = sample.json()["payload"]
        pred = requests.post(f"{BASE_URL}/predict", json=payload, timeout=10)
        check("POST /predict with dataset sample returns 200", pred.status_code == 200,
              f"status={pred.status_code}")
        if pred.ok:
            print(f"       predicted PM2.5 = {pred.json()['prediction_pm25']} µg/m³ "
                  f"({pred.json()['pm25_category']})")

    bad = dict(payload) if sample.ok else {}
    bad["PM10"] = -5
    invalid = requests.post(f"{BASE_URL}/predict", json=bad, timeout=10)
    check("Invalid input is rejected with 422", invalid.status_code == 422, f"status={invalid.status_code}")

    passed = sum(results)
    print(f"\n{passed}/{len(results)} checks passed.")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
