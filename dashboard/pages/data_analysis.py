import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import plotly.express as px  # noqa: E402
import streamlit as st  # noqa: E402

from dashboard.common import require_data  # noqa: E402
from src.features.engineering import POLLUTANT_COLS, TARGET, WEATHER_COLS  # noqa: E402

st.title("Data Analysis")
df = require_data()
ANALYSIS_COLS = [TARGET] + POLLUTANT_COLS + WEATHER_COLS

st.sidebar.header("Filters")
min_d, max_d = df["timestamp"].min().date(), df["timestamp"].max().date()
picked = st.sidebar.date_input("Date range", value=(min_d, max_d), min_value=min_d, max_value=max_d)
start, end = (picked[0], picked[1]) if isinstance(picked, (list, tuple)) and len(picked) == 2 else (min_d, max_d)
pollutants = st.sidebar.multiselect("Pollutants", [TARGET] + POLLUTANT_COLS, default=[TARGET, "PM10"])
day_type = st.sidebar.selectbox("Day type", ["All", "Weekday", "Weekend"])
resolution = st.sidebar.selectbox("Trend resolution", ["Daily", "Monthly"])

dates = df["timestamp"].dt.date
filtered = df[(dates >= start) & (dates <= end)]
if day_type != "All":
    is_weekend = filtered["day_of_week"] >= 5
    filtered = filtered[is_weekend] if day_type == "Weekend" else filtered[~is_weekend]
if filtered.empty or not pollutants:
    st.warning("No data for the selected filters.")
    st.stop()

tab_trend, tab_dist, tab_corr, tab_compare = st.tabs(
    ["Trends", "Distributions", "Correlations", "Daily & monthly comparisons"])

with tab_trend:
    rule = "D" if resolution == "Daily" else "MS"
    series = filtered.set_index("timestamp")[pollutants].resample(rule).mean().reset_index()
    fig = px.line(series, x="timestamp", y=pollutants, labels={"value": "µg/m³", "timestamp": ""})
    st.plotly_chart(fig, use_container_width=True)
    csv = filtered[["timestamp"] + ANALYSIS_COLS].to_csv(index=False).encode("utf-8")
    st.download_button("Download filtered data (CSV)", csv, file_name="filtered_air_quality.csv",
                       mime="text/csv")

with tab_dist:
    column = st.selectbox("Pollutant", pollutants)
    fig = px.histogram(filtered, x=column, nbins=60, marginal="box", labels={column: "µg/m³"})
    st.plotly_chart(fig, use_container_width=True)
    stats = filtered[column].describe(percentiles=[0.5, 0.9, 0.99]).round(2)
    st.dataframe(stats.to_frame("value"), use_container_width=True)

with tab_corr:
    corr = filtered[ANALYSIS_COLS].corr().round(2)
    fig = px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                    aspect="auto")
    st.plotly_chart(fig, use_container_width=True)

with tab_compare:
    months = filtered.groupby(filtered["timestamp"].dt.month)[pollutants].mean().reset_index()
    months = months.rename(columns={"timestamp": "month"})
    month_names = {i: m for i, m in enumerate(["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                                              "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"], start=1)}
    months["month"] = months["month"].map(month_names)
    fig = px.bar(months, x="month", y=pollutants, barmode="group", labels={"value": "Mean µg/m³"},
                 title="Monthly averages")
    st.plotly_chart(fig, use_container_width=True)
    days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    weekly = filtered.groupby("day_of_week")[pollutants].mean().reset_index()
    weekly["day_of_week"] = weekly["day_of_week"].map(dict(enumerate(days)))
    fig = px.bar(weekly, x="day_of_week", y=pollutants, barmode="group",
                 labels={"value": "Mean µg/m³"}, title="Day-of-week averages")
    st.plotly_chart(fig, use_container_width=True)
