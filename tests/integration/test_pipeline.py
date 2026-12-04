import json

import numpy as np
import pandas as pd

from src.pipeline import train_from_clean_data


def test_pipeline_outputs_exist_and_metrics_are_finite(trained_summary, tiny_cfg):
    assert trained_summary["selected_model"] in tiny_cfg["model"]["candidates"]
    assert all(np.isfinite(v) for v in trained_summary["test_metrics"].values())
    reports = tiny_cfg["paths"]["reports_dir"]
    for name in ["model_comparison.csv", "feature_importance.csv", "test_predictions.csv",
                 "metrics.json", "eda/insights.json", "figures/daily_trend.png"]:
        assert (reports / name).exists(), name
    assert (tiny_cfg["paths"]["model_dir"] / "current" / "model.joblib").exists()
    assert (tiny_cfg["paths"]["model_dir"] / "current" / "metadata.json").exists()


def test_split_has_no_temporal_leakage(tiny_cfg):
    processed = pd.read_csv(tiny_cfg["paths"]["processed_csv"], parse_dates=["timestamp"])
    train_max = processed.loc[processed["split"] == "train", "timestamp"].max()
    val_min = processed.loc[processed["split"] == "val", "timestamp"].min()
    test_min = processed.loc[processed["split"] == "test", "timestamp"].min()
    assert train_max < val_min < test_min
    assert set(processed["split"]) == {"train", "val", "test"}


def test_registry_increments_version(tiny_cfg, clean_frame):
    second = train_from_clean_data(clean_frame.copy(), tiny_cfg)
    assert second["model_version"] == "v2"
    metadata = json.loads((tiny_cfg["paths"]["model_dir"] / "current" / "metadata.json").read_text())
    assert metadata["model_version"] == "v2"
    assert "feature_profile" in metadata and "test_metrics" in metadata
