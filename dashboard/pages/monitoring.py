import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.api_client import APIClient, APIClientError
from dashboard.common import get_config, load_clean_data
from src.features.engineering import FEATURE_COLUMNS, build_features
from src.models.registry import ModelNotFoundError, load_current_metadata
from src.monitoring.drift import read_prediction_log

st.title("Monitoring")
cfg = get_config()
mon = cfg["monitoring"]
api = APIClient()

# API and model health
st.subheader("Model and API health")
try:
    health = api.health()
    st.success(
        f"API status: {health['status']} · "
        f"model loaded: {health['model_loaded']} · "
        f"version {health.get('model_version')}"
    )
except APIClientError as exc:
    st.error(str(exc))
    st.stop()

# Data drift from FastAPI
st.subheader("Data drift (training reference vs recent data)")
try:
    drift = api.drift()
except APIClientError as exc:
    st.error(f"Drift results unavailable: {exc}")
    drift = None

if drift:
    c1, c2, c3 = st.columns(3)
    c1.metric("Overall drift status", drift["overall_status"].capitalize())
    c2.metric("Recent hours compared", f"{drift['current_hours']:,}")
    c3.metric(
        "Reference (training) period ends",
        drift["reference_until"][:10],
    )

    st.caption(
        f"Current window: {drift['current_from'][:10]} to "
        f"{drift['current_to'][:10]}. "
        f"PSI thresholds: warning ≥ {drift['psi_warning_threshold']}, "
        f"drift ≥ {drift['psi_drift_threshold']}."
    )

    table = pd.DataFrame(drift["features"])

    def _row_style(row: pd.Series) -> list[str]:
        colour = {
            "stable": "#e6f4ea",
            "warning": "#fff4d6",
            "drift": "#fde2e1",
        }.get(row["status"], "#eeeeee")
        return [f"background-color: {colour}"] * len(row)

    st.dataframe(
        table.style.apply(_row_style, axis=1),
        use_container_width=True,
    )
    feature_options = table["feature"].tolist()
else:
    feature_options = FEATURE_COLUMNS

# Reference vs recent distribution chart
try:
    metadata = load_current_metadata(cfg["paths"]["model_dir"])
except ModelNotFoundError as exc:
    st.error(str(exc))
    st.stop()

df = load_clean_data()

if df is None:
    st.error("Processed data not found. Run the training pipeline.")
    st.stop()

if feature_options:
    feature = st.selectbox(
        "Compare a feature: training reference vs recent data",
        feature_options,
    )

    cutoff = (
        df["timestamp"].max()
        - pd.Timedelta(days=mon["recent_window_days"])
    )

    recent_features = build_features(
        df[df["timestamp"] > cutoff]
    )

    reference_values = build_features(
        df.loc[
            df["timestamp"]
            <= pd.Timestamp(metadata["split_dates"]["train_end"]),
            :,
        ]
    )[feature]

    ref = metadata["feature_profile"][feature]

    plot_df = pd.concat(
        [
            pd.DataFrame({
                "value": reference_values.sample(
                    min(len(reference_values), 20000),
                    random_state=cfg["random_seed"],
                ),
                "group": "Training reference",
            }),
            pd.DataFrame({
                "value": recent_features[feature],
                "group": "Recent",
            }),
        ],
        ignore_index=True,
    )

    fig = px.histogram(
        plot_df,
        x="value",
        color="group",
        nbins=50,
        histnorm="probability",
        barmode="overlay",
        opacity=0.6,
        title=(
            f"{feature}: reference mean {ref['mean']:.2f}, "
            f"std {ref['std']:.2f}"
        ),
    )

    st.plotly_chart(fig, use_container_width=True)

# Anomalies from FastAPI
st.subheader("Anomalies")

try:
    anomalies = api.anomalies(limit=20)
except APIClientError as exc:
    st.error(f"Anomaly results unavailable: {exc}")
    anomalies = None

if anomalies:
    outliers = anomalies["data_outliers"]

    a, b, c = st.columns(3)

    a.metric(
        "Unusual prediction requests",
        f"{anomalies['prediction_alert_count']:,}",
    )
    b.metric(
        "Flagged PM2.5 hours (all data)",
        f"{outliers['total_flagged_hours']:,}",
    )
    c.metric(
        f"Flagged hours, last {outliers['window_days']} days",
        f"{outliers['flagged_hours_in_window']:,}",
    )

    if anomalies["prediction_alerts"]:
        st.write("Recent unusual prediction requests:")

        rows = [
            {
                "timestamp": r["timestamp"],
                "predicted PM2.5": r["prediction"],
                "alerts": "; ".join(r["alerts"]),
            }
            for r in anomalies["prediction_alerts"]
        ]

        st.dataframe(
            pd.DataFrame(rows),
            use_container_width=True,
        )
    else:
        st.success(
            "No unusual prediction requests have been recorded."
        )

    if outliers["recent"]:
        st.write(
            "Most recent flagged PM2.5 readings "
            "(spikes beyond the IQR fence, kept in the data):"
        )
        st.dataframe(
            pd.DataFrame(outliers["recent"]),
            use_container_width=True,
        )

# Prediction log chart
st.subheader("Prediction monitoring")

log = read_prediction_log(cfg["paths"]["log_path"])

if log.empty:
    st.info(
        "No predictions logged yet. Make a prediction on the "
        "Prediction page or run scripts.api_test."
    )
else:
    a, b = st.columns(2)

    a.metric("Predictions logged", f"{len(log):,}")
    b.metric(
        "Mean predicted PM2.5",
        f"{log['prediction'].mean():.1f} µg/m³",
    )

    st.plotly_chart(
        px.line(
            log,
            x="timestamp",
            y="prediction",
            title="Predictions over time",
        ),
        use_container_width=True,
    )

    st.download_button(
        "Download prediction log (CSV)",
        log.to_csv(index=False).encode("utf-8"),
        file_name="prediction_log.csv",
        mime="text/csv",
    )