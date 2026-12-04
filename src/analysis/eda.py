"""Exploratory data analysis, statistical tests and figure generation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from src.features.engineering import POLLUTANT_COLS, TARGET, WEATHER_COLS  # noqa: E402
from src.inference.aqi import PM25_USG_THRESHOLD  # noqa: E402
from src.utils.io_utils import write_json  # noqa: E402
from src.utils.logging_utils import get_logger  # noqa: E402

logger = get_logger(__name__)
ANALYSIS_COLS = [TARGET] + POLLUTANT_COLS + WEATHER_COLS
SEASON_MAP = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
              6: "Summer", 7: "Summer", 8: "Summer", 9: "Autumn", 10: "Autumn", 11: "Autumn"}
SEASON_ORDER = ["Winter", "Spring", "Summer", "Autumn"]
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def summary_statistics(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    desc = df[cols].describe().T
    desc["skew"] = df[cols].skew()
    desc["kurtosis"] = df[cols].kurt()
    return desc.round(3)


def correlation_matrix(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    return df[cols].corr(method="pearson").round(3)


def target_correlations(df: pd.DataFrame, cols: list[str], target: str) -> pd.DataFrame:
    rows = []
    for col in cols:
        if col == target:
            continue
        r, p = stats.pearsonr(df[col], df[target])
        rho, _ = stats.spearmanr(df[col], df[target])
        rows.append({"feature": col, "pearson_r": round(float(r), 3),
                     "p_value": float(p), "spearman_rho": round(float(rho), 3)})
    return pd.DataFrame(rows).sort_values("pearson_r", key=lambda s: s.abs(), ascending=False)


def seasonal_kruskal(df: pd.DataFrame, target: str) -> dict[str, float]:
    groups = [g[target].to_numpy() for _, g in df.groupby("season")]
    stat, p = stats.kruskal(*groups)
    return {"statistic": float(stat), "p_value": float(p)}


def temporal_profiles(df: pd.DataFrame, cols: list[str]) -> dict[str, pd.DataFrame]:
    ts = df.set_index("timestamp")
    return {
        "daily": ts[cols].resample("D").mean(),
        "monthly": df.groupby("month")[cols].mean().reindex(range(1, 13)),
        "seasonal": df.groupby("season")[cols].mean().reindex(SEASON_ORDER),
        "hourly": df.groupby("hour")[cols].mean(),
        "day_type": df.groupby("day_type")[cols].mean(),
    }


def build_insights(df: pd.DataFrame, profiles: dict[str, pd.DataFrame],
                   correlations: pd.DataFrame, kruskal: dict[str, float]) -> dict[str, Any]:
    seasonal = profiles["seasonal"][TARGET]
    hourly = profiles["hourly"][TARGET]
    day_type = profiles["day_type"][TARGET]
    strongest = correlations.iloc[0]
    return {
        "highest_season": str(seasonal.idxmax()),
        "highest_season_mean": round(float(seasonal.max()), 2),
        "lowest_season": str(seasonal.idxmin()),
        "lowest_season_mean": round(float(seasonal.min()), 2),
        "peak_hour": int(hourly.idxmax()),
        "peak_hour_mean": round(float(hourly.max()), 2),
        "weekend_vs_weekday_pct": round(float((day_type["Weekend"] / day_type["Weekday"] - 1) * 100), 2),
        "strongest_correlation_feature": str(strongest["feature"]),
        "strongest_correlation_r": float(strongest["pearson_r"]),
        "share_hours_usg_or_worse_pct": round(float((df[TARGET] >= PM25_USG_THRESHOLD).mean() * 100), 2),
        "seasonal_kruskal_p_value": kruskal["p_value"],
    }


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _plot_daily(daily: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(daily.index, daily[TARGET], lw=0.8, alpha=0.6, label="Daily mean")
    ax.plot(daily.index, daily[TARGET].rolling(30, min_periods=7).mean(), color="crimson", lw=1.8,
            label="30-day rolling mean")
    ax.set(title="Daily mean PM2.5", ylabel="µg/m³")
    ax.legend()
    _save(fig, path)


def _plot_monthly_box(df: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 4))
    groups = [df.loc[df["month"] == m, TARGET].to_numpy() for m in range(1, 13)]
    ax.boxplot(groups, showfliers=False)
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(MONTH_NAMES)
    ax.set(title="PM2.5 by month (outliers hidden)", ylabel="µg/m³")
    _save(fig, path)


def _plot_hourly(hourly: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(hourly.index, hourly[TARGET], marker="o")
    ax.set(title="Average PM2.5 by hour of day", xlabel="Hour", ylabel="µg/m³")
    _save(fig, path)


def _plot_histogram(df: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(df[TARGET], bins=80, color="steelblue")
    ax.set(title="PM2.5 distribution", xlabel="µg/m³", ylabel="Hours")
    _save(fig, path)


def _plot_corr(corr: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr)))
    ax.set_yticklabels(corr.index)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_title("Pearson correlation")
    _save(fig, path)


def run_eda(df: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, Any]:
    """Run EDA on the clean frame, write CSV/JSON/PNG outputs and return key insights."""
    reports = Path(cfg["paths"]["reports_dir"])
    eda_dir, fig_dir = reports / "eda", reports / "figures"
    eda_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    d = df.copy()
    d["timestamp"] = pd.to_datetime(d["timestamp"])
    d["season"] = d["month"].map(SEASON_MAP)
    d["day_type"] = np.where(d["day_of_week"] >= 5, "Weekend", "Weekday")

    summary_statistics(d, ANALYSIS_COLS).to_csv(eda_dir / "summary_statistics.csv")
    corr = correlation_matrix(d, ANALYSIS_COLS)
    corr.to_csv(eda_dir / "correlation_matrix.csv")
    correlations = target_correlations(d, ANALYSIS_COLS, TARGET)
    correlations.to_csv(eda_dir / "target_correlations.csv", index=False)
    kruskal = seasonal_kruskal(d, TARGET)
    profiles = temporal_profiles(d, ANALYSIS_COLS)
    for name, table in profiles.items():
        table.to_csv(eda_dir / f"{name}_profile.csv")

    _plot_daily(profiles["daily"], fig_dir / "daily_trend.png")
    _plot_monthly_box(d, fig_dir / "monthly_boxplot.png")
    _plot_hourly(profiles["hourly"], fig_dir / "hourly_profile.png")
    _plot_histogram(d, fig_dir / "pm25_distribution.png")
    _plot_corr(corr, fig_dir / "correlation_heatmap.png")

    insights = build_insights(d, profiles, correlations, kruskal)
    write_json(eda_dir / "insights.json", insights)
    logger.info("EDA written to %s", eda_dir)
    return insights
