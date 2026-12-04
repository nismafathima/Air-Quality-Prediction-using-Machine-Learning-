import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st  # noqa: E402

from dashboard.api_client import APIClient, APIClientError  # noqa: E402
from dashboard.common import FIELD_SPECS, require_data  # noqa: E402

st.title("PM2.5 Prediction")
st.write("Enter pollutant and weather measurements, or load a real observation from the dataset. "
         "Predictions are returned by the FastAPI backend.")
df = require_data()


def _load_example() -> None:
    try:
        sample = APIClient().sample_request()
    except APIClientError as exc:
        st.session_state["example_message"] = ("error", str(exc))
        return
    for key, value in sample["payload"].items():
        st.session_state[f"input_{key}"] = value
    st.session_state["example_message"] = (
        "info",
        f"Loaded a real observation from {sample['source_timestamp']} "
        f"(observed PM2.5: {sample['observed_pm25']:.1f} µg/m³).")


def _reset_defaults() -> None:
    for key, spec in FIELD_SPECS.items():
        st.session_state[f"input_{key}"] = spec["default"]
    st.session_state.pop("example_message", None)


for key, spec in FIELD_SPECS.items():
    st.session_state.setdefault(f"input_{key}", spec["default"])

btn1, btn2, _ = st.columns([2, 2, 6])
btn1.button("Load example from dataset", on_click=_load_example)
btn2.button("Reset to defaults", on_click=_reset_defaults)

message = st.session_state.get("example_message")
if message:
    getattr(st, message[0])(message[1])

with st.form("prediction_form"):
    fields = list(FIELD_SPECS.items())
    cols = st.columns(3)
    for i, (name, spec) in enumerate(fields):
        with cols[i % 3]:
            if spec["kind"] == "int":
                st.number_input(spec["label"], key=f"input_{name}", min_value=int(spec["min"]),
                                max_value=int(spec["max"]), step=int(spec["step"]))
            else:
                st.number_input(spec["label"], key=f"input_{name}", min_value=float(spec["min"]),
                                max_value=float(spec["max"]), step=float(spec["step"]), format="%.2f")
    submitted = st.form_submit_button("Predict PM2.5", type="primary")

if submitted:
    payload = {}
    for name, spec in FIELD_SPECS.items():
        value = st.session_state[f"input_{name}"]
        payload[name] = int(value) if spec["kind"] == "int" else float(value)
    try:
        result = APIClient().predict(payload)
    except APIClientError as exc:
        st.error(f"Prediction failed: {exc}")
    else:
        st.session_state["last_result"] = result

result = st.session_state.get("last_result")
if result:
    st.divider()
    a, b, c = st.columns(3)
    a.metric("Predicted PM2.5", f"{result['prediction_pm25']:.1f} µg/m³")
    b.metric("Concentration category", result["pm25_category"])
    c.metric("Approximate AQI", result["approx_aqi"] if result["approx_aqi"] is not None else "n/a")
    st.info(result["explanation"])
    for alert in result["alerts"]:
        st.warning(f"Unusual input: {alert}")
    st.caption(f"Model version {result['model_version']} · {result['timestamp']}")
