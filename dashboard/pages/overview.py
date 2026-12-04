import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st  # noqa: E402

import pandas as pd  # noqa: E402

from dashboard.common import load_report_json, require_data, row_to_payload  # noqa: E402
from dashboard.api_client import APIClient, APIClientError  # noqa: E402
from src.features.engineering import POLLUTANT_COLS, TARGET  # noqa: E402
from src.inference.aqi import PM25_USG_THRESHOLD  # noqa: E402

st.title("Air Quality Overview")
df = require_data()
st.caption(f"Station data from {df['timestamp'].min():%d %b %Y} to {df['timestamp'].max():%d %b %Y} "
           f"· {len(df):,} hourly records")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Average PM2.5", f"{df[TARGET].mean():.1f} µg/m³")
c2.metric("Peak hourly PM2.5", f"{df[TARGET].max():.0f} µg/m³")
c3.metric("Hours at USG or worse", f"{(df[TARGET] >= PM25_USG_THRESHOLD).mean() * 100:.1f}%")
latest = df.iloc[-1]
c4.metric("Latest observed PM2.5", f"{latest[TARGET]:.1f} µg/m³",
          help=f"{latest['timestamp']:%d %b %Y %H:00}")

left, right = st.columns([3, 2])
with left:
    st.subheader("Last 7 days of observations")
    recent = df.tail(168)
    st.line_chart(recent.set_index("timestamp")[[TARGET] + POLLUTANT_COLS[:2]], height=300)

with right:
    st.subheader("Latest model prediction")
    st.caption("Predicted through the FastAPI backend from the latest observed inputs.")
    try:
        result = APIClient().predict(row_to_payload(latest))
        st.metric("Predicted PM2.5", f"{result['prediction_pm25']:.1f} µg/m³",
                  delta=f"{result['prediction_pm25'] - latest[TARGET]:+.1f} vs observed")
        st.write(f"Category: **{result['pm25_category']}**")
        st.caption(result["explanation"])
    except APIClientError as exc:
        st.warning(f"Prediction unavailable: {exc}")

st.subheader("Key insights")
insights = load_report_json("eda/insights.json")
if insights:
    st.markdown(
        f"- Highest average PM2.5 occurs in **{insights['highest_season']}** "
        f"({insights['highest_season_mean']:.1f} µg/m³), lowest in {insights['lowest_season']} "
        f"({insights['lowest_season_mean']:.1f} µg/m³).\n"
        f"- Average PM2.5 peaks around **{insights['peak_hour']:02d}:00**.\n"
        f"- Weekend averages differ from weekdays by **{insights['weekend_vs_weekday_pct']:+.1f}%**.\n"
        f"- Strongest linear correlate of PM2.5 is **{insights['strongest_correlation_feature']}** "
        f"(r = {insights['strongest_correlation_r']:.2f}), a same-hour measurement.\n"
        f"- Seasonal differences are statistically significant (Kruskal-Wallis p = "
        f"{insights['seasonal_kruskal_p_value']:.2e})."
    )
else:
    st.info("EDA insights not found. Run the training pipeline.")
