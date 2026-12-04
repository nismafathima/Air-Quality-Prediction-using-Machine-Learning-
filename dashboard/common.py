"""Shared dashboard helpers: cached data loading, API status and input field definitions."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from dashboard.api_client import APIClient, APIClientError  # noqa: E402
from src.features.engineering import POLLUTANT_COLS, TARGET, WEATHER_COLS  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.io_utils import read_json  # noqa: E402

PAYLOAD_FIELDS = POLLUTANT_COLS + WEATHER_COLS + ["hour", "month", "day_of_week"]

# Mirrors the API validation bounds so the form rejects bad values before submission.
FIELD_SPECS = {
    "PM10": dict(label="PM10 (µg/m³)", min=0.0, max=2000.0, step=1.0, default=80.0, kind="float"),
    "SO2": dict(label="SO2 (µg/m³)", min=0.0, max=1000.0, step=1.0, default=12.0, kind="float"),
    "NO2": dict(label="NO2 (µg/m³)", min=0.0, max=1000.0, step=1.0, default=40.0, kind="float"),
    "CO": dict(label="CO (µg/m³)", min=0.0, max=50000.0, step=10.0, default=900.0, kind="float"),
    "O3": dict(label="O3 (µg/m³)", min=0.0, max=1000.0, step=1.0, default=45.0, kind="float"),
    "TEMP": dict(label="Temperature (°C)", min=-50.0, max=60.0, step=0.5, default=10.0, kind="float"),
    "PRES": dict(label="Pressure (hPa)", min=900.0, max=1100.0, step=0.5, default=1015.0, kind="float"),
    "DEWP": dict(label="Dew point (°C)", min=-60.0, max=40.0, step=0.5, default=-5.0, kind="float"),
    "RAIN": dict(label="Rain (mm)", min=0.0, max=500.0, step=0.1, default=0.0, kind="float"),
    "WSPM": dict(label="Wind speed (m/s)", min=0.0, max=60.0, step=0.1, default=2.0, kind="float"),
    "hour": dict(label="Hour of day", min=0, max=23, step=1, default=8, kind="int"),
    "month": dict(label="Month", min=1, max=12, step=1, default=1, kind="int"),
    "day_of_week": dict(label="Day of week (0=Mon)", min=0, max=6, step=1, default=2, kind="int"),
}


def row_to_payload(row) -> dict:
    return {k: (int(row[k]) if k in ("hour", "month", "day_of_week") else float(row[k]))
            for k in PAYLOAD_FIELDS}


def get_api_client() -> APIClient:
    return APIClient()


@st.cache_resource
def get_config():
    return load_config()


@st.cache_data(ttl=15, show_spinner=False)
def fetch_health(base_url: str) -> dict:
    try:
        return {"ok": True, "data": APIClient(base_url).health()}
    except APIClientError as exc:
        return {"ok": False, "error": str(exc)}


def sidebar_status() -> None:
    import os
    st.sidebar.subheader("API status")
    status = fetch_health(os.getenv("API_BASE_URL", "http://127.0.0.1:8000"))
    if status["ok"]:
        data = status["data"]
        if data.get("model_loaded"):
            st.sidebar.success(f"Online · model {data.get('model_version')}")
        else:
            st.sidebar.warning("API online, but no model is loaded.")
    else:
        st.sidebar.error(status["error"])


@st.cache_data(show_spinner=False)
def load_clean_data() -> pd.DataFrame | None:
    path = get_config()["paths"]["processed_csv"]
    if not path.exists():
        return None
    return pd.read_csv(path, parse_dates=["timestamp"])


def require_data() -> pd.DataFrame:
    df = load_clean_data()
    if df is None:
        st.error("No processed data found. Run `python -m scripts.run_pipeline` first.")
        st.stop()
    return df


@st.cache_data(show_spinner=False)
def load_report_csv(name: str) -> pd.DataFrame | None:
    path = get_config()["paths"]["reports_dir"] / name
    return pd.read_csv(path) if path.exists() else None


@st.cache_data(show_spinner=False)
def load_report_json(name: str) -> dict | None:
    path = get_config()["paths"]["reports_dir"] / name
    return read_json(path) if path.exists() else None
