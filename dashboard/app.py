"""Streamlit entry point. Run from the project root:  streamlit run dashboard/app.py"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from dashboard.common import sidebar_status  # noqa: E402

st.set_page_config(page_title="Air Quality Intelligence", layout="wide")

pages = [
    st.Page("pages/overview.py", title="Overview", default=True),
    st.Page("pages/data_analysis.py", title="Data Analysis"),
    st.Page("pages/prediction.py", title="Prediction"),
    st.Page("pages/model_performance.py", title="Model Performance"),
    st.Page("pages/monitoring.py", title="Monitoring"),
]
navigation = st.navigation(pages)
sidebar_status()
navigation.run()
