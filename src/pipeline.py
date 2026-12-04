"""End-to-end training pipeline:
download -> load -> validate/clean -> EDA -> split -> train/compare -> evaluate -> register -> track (MLflow).
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.analysis.eda import run_eda
from src.data.clean import clean_station_data
from src.data.download import download_dataset
from src.data.loader import load_station_csv
from src.data.split import time_split
from src.features.engineering import FEATURE_COLUMNS, TARGET, make_xy
from src.models.registry import save_model_version
from src.models.train import (comparison_table, permutation_importance_table, select_best,
                              train_and_evaluate)
from src.monitoring.drift import reference_profile
from src.utils.config import config_hash, load_config
from src.utils.io_utils import write_json
from src.utils.logging_utils import get_logger, setup_logging
from src.utils.seed import set_seed

logger = get_logger(__name__)


def run_training_pipeline(cfg: dict[str, Any] | None = None, force_download: bool = False) -> dict[str, Any]:
    setup_logging()
    cfg = cfg or load_config()
    set_seed(cfg["random_seed"])
    raw_dir = download_dataset(cfg["dataset"]["url"], cfg["paths"]["raw_dir"], force=force_download,
                               station=cfg["dataset"]["station"])
    raw = load_station_csv(raw_dir, cfg["dataset"]["station"])
    clean, validation_report = clean_station_data(raw, cfg)
    return train_from_clean_data(clean, cfg, validation_report=validation_report, source_rows=len(raw))


def train_from_clean_data(clean: pd.DataFrame, cfg: dict[str, Any],
                          validation_report: dict[str, Any] | None = None,
                          source_rows: int | None = None) -> dict[str, Any]:
    """Train, compare, evaluate and register models from a cleaned hourly frame."""
    set_seed(cfg["random_seed"])
    paths = cfg["paths"]
    reports_dir = Path(paths["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    clean = clean.reset_index(drop=True).copy()
    clean["timestamp"] = pd.to_datetime(clean["timestamp"])
    train_df, val_df, test_df = time_split(clean, cfg["split"]["train_end"], cfg["split"]["val_end"])
    clean["split"] = ""
    clean.loc[train_df.index, "split"] = "train"
    clean.loc[val_df.index, "split"] = "val"
    clean.loc[test_df.index, "split"] = "test"
    Path(paths["processed_csv"]).parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(paths["processed_csv"], index=False)
    if validation_report is not None:
        write_json(reports_dir / "validation_report.json", validation_report)

    insights = run_eda(clean.drop(columns=["split"]), cfg)

    X_train, y_train = make_xy(train_df)
    X_val, y_val = make_xy(val_df)
    X_test, y_test = make_xy(test_df)
    results = train_and_evaluate(X_train, y_train, X_val, y_val, X_test, y_test, cfg)

    metric = cfg["model"]["selection_metric"]
    best_name = select_best(results, metric)
    best = results[best_name]
    comparison = comparison_table(results)
    comparison.to_csv(reports_dir / "model_comparison.csv", index=False)

    importance = permutation_importance_table(best["model"], X_test, y_test, cfg)
    importance.to_csv(reports_dir / "feature_importance.csv", index=False)

    residuals = pd.DataFrame({
        "timestamp": test_df["timestamp"].to_numpy(),
        "actual": y_test.to_numpy(),
        "predicted": best["test_predictions"],
    })
    residuals["residual"] = residuals["actual"] - residuals["predicted"]
    residuals.to_csv(reports_dir / "test_predictions.csv", index=False)
    residual_summary = {
        "mean_residual": round(float(residuals["residual"].mean()), 3),
        "std_residual": round(float(residuals["residual"].std()), 3),
        "share_within_10_ugm3": round(float((residuals["residual"].abs() <= 10).mean()), 4),
    }
    write_json(reports_dir / "residual_summary.json", residual_summary)

    profile = reference_profile(X_train, FEATURE_COLUMNS, bins=cfg["monitoring"]["psi_bins"])
    target_stats = {
        "mean": float(y_train.mean()), "median": float(y_train.median()),
        "p90": float(y_train.quantile(0.90)), "p95": float(y_train.quantile(0.95)),
    }
    metadata = {
        "model_name": best_name,
        "target": TARGET,
        "station": cfg["dataset"]["station"],
        "dataset_name": cfg["dataset"]["name"],
        "features": FEATURE_COLUMNS,
        "selection_metric": metric,
        "selection_split": "validation",
        "validation_metrics": best["val"],
        "test_metrics": best["test"],
        "candidate_metrics": comparison.to_dict(orient="records"),
        "feature_importance": importance.head(15).to_dict(orient="records"),
        "residual_summary": residual_summary,
        "feature_profile": profile,
        "target_stats": target_stats,
        "split_rows": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
        "split_dates": {"train_end": cfg["split"]["train_end"], "val_end": cfg["split"]["val_end"]},
        "random_seed": cfg["random_seed"],
        "source_rows": source_rows,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    registered = save_model_version(best["model"], metadata, cfg)
    run_id = log_to_mlflow(cfg, results, best_name, registered["version_dir"], reports_dir,
                           registered["version"])

    summary = {
        "model_version": registered["version"],
        "selected_model": best_name,
        "selection_metric": metric,
        "validation_metrics": best["val"],
        "test_metrics": best["test"],
        "comparison": comparison.to_dict(orient="records"),
        "split_rows": metadata["split_rows"],
        "residual_summary": residual_summary,
        "eda_insights": insights,
        "config_hash": config_hash(cfg),
        "mlflow_run_id": run_id,
        "processed_csv": str(paths["processed_csv"]),
        "model_dir": str(registered["current_dir"]),
        "reports_dir": str(reports_dir),
    }
    write_json(reports_dir / "metrics.json", summary)
    logger.info("Pipeline complete. Selected %s (%s).", best_name, registered["version"])
    return summary


def log_to_mlflow(cfg, results, best_name, version_dir: Path, reports_dir: Path, version: str) -> str | None:
    mcfg = cfg["mlflow"]
    if not mcfg.get("enabled", True):
        return None
    import mlflow
    import mlflow.sklearn

    tracking_dir = Path(cfg["paths"]["mlruns_dir"])
    tracking_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(tracking_dir.as_uri())
    mlflow.set_experiment(mcfg["experiment_name"])
    with mlflow.start_run(run_name=f"train-{version}") as parent:
        mlflow.log_params({"selected_model": best_name, "random_seed": cfg["random_seed"],
                           "selection_metric": cfg["model"]["selection_metric"],
                           "config_hash": config_hash(cfg)})
        for name, res in results.items():
            with mlflow.start_run(run_name=name, nested=True):
                params = cfg["model"].get(name, {})
                mlflow.log_params({"model": name, **{k: v for k, v in params.items()
                                                     if isinstance(v, (int, float, str))}})
                mlflow.log_metrics({f"val_{k}": v for k, v in res["val"].items()})
                mlflow.log_metrics({f"test_{k}": v for k, v in res["test"].items()})
        mlflow.log_metrics({f"selected_test_{k}": v for k, v in results[best_name]["test"].items()})
        mlflow.sklearn.log_model(results[best_name]["model"], artifact_path="model")
        mlflow.log_artifacts(str(reports_dir), artifact_path="reports")
        mlflow.log_artifact(str(version_dir / "metadata.json"), artifact_path="registry")
        return parent.info.run_id
