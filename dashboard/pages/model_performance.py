import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from dashboard.common import load_report_csv, load_report_json  # noqa: E402

st.title("Model Performance")
metrics = load_report_json("metrics.json")
comparison = load_report_csv("model_comparison.csv")
if metrics is None or comparison is None:
    st.error("Model reports not found. Run `python -m scripts.run_pipeline` first.")
    st.stop()

st.caption(f"Selected model **{metrics['selected_model']}** (lowest validation {metrics['selection_metric']}). "
           "Test-set scores are reported for the chosen model only and were not used for selection.")

t = metrics["test_metrics"]
a, b, c = st.columns(3)
a.metric("Test MAE", f"{t['MAE']:.2f} µg/m³")
b.metric("Test RMSE", f"{t['RMSE']:.2f} µg/m³")
c.metric("Test R²", f"{t['R2']:.3f}")

st.subheader("Model comparison")
st.dataframe(comparison, use_container_width=True)
melted = comparison.melt(id_vars="model", value_vars=["val_MAE", "test_MAE"],
                         var_name="split", value_name="MAE")
st.plotly_chart(px.bar(melted, x="model", y="MAE", color="split", barmode="group",
                       title="MAE by model (µg/m³)"), use_container_width=True)

st.subheader("Actual vs predicted (test period)")
preds = load_report_csv("test_predictions.csv")
if preds is not None:
    preds["timestamp"] = preds["timestamp"].astype(str)
    sample = preds.sample(min(3000, len(preds)), random_state=42).copy()
    sample["error"] = sample["actual"] - sample["predicted"]
    lo, hi = float(min(preds["actual"].min(), preds["predicted"].min())), float(max(preds["actual"].max(), preds["predicted"].max()))
    scatter = go.Figure()
    scatter.add_trace(go.Scatter(x=sample["actual"], y=sample["predicted"], mode="markers",
                                 marker=dict(size=4, opacity=0.4), name="Hours"))
    scatter.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="Perfect prediction",
                                 line=dict(color="crimson", dash="dash")))
    scatter.update_layout(xaxis_title="Actual PM2.5", yaxis_title="Predicted PM2.5")
    st.plotly_chart(scatter, use_container_width=True)
    recent = preds.tail(24 * 30)
    line = go.Figure()
    line.add_trace(go.Scatter(x=recent["timestamp"], y=recent["actual"], name="Actual"))
    line.add_trace(go.Scatter(x=recent["timestamp"], y=recent["predicted"], name="Predicted"))
    line.update_layout(title="Last 30 days of the test period", yaxis_title="µg/m³")
    st.plotly_chart(line, use_container_width=True)

    st.subheader("Residual analysis")
    left, right = st.columns(2)
    with left:
        st.plotly_chart(px.histogram(preds, x="residual", nbins=80, title="Residual distribution"),
                        use_container_width=True)
    with right:
        st.plotly_chart(px.scatter(sample, x="predicted", y="error", opacity=0.4,
                                   title="Residuals vs predicted", labels={"error": "residual"}), use_container_width=True)
    summary = metrics.get("residual_summary", {})
    st.write(f"Mean residual {summary.get('mean_residual')} µg/m³; "
             f"{summary.get('share_within_10_ugm3', 0) * 100:.1f}% of test hours within ±10 µg/m³.")

st.subheader("Feature importance (permutation, increase in MAE)")
importance = load_report_csv("feature_importance.csv")
if importance is not None:
    fig = px.bar(importance, x="importance_mae_increase", y="feature", orientation="h",
                 error_x="importance_std", title="Higher bar = model relies more on this input")
    fig.update_layout(yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig, use_container_width=True)

st.download_button("Download model comparison (CSV)", comparison.to_csv(index=False).encode("utf-8"),
                   file_name="model_comparison.csv", mime="text/csv")
