"""Model definitions, training, evaluation, comparison and permutation feature importance."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def build_model(name: str, cfg: dict[str, Any]):
    """Create an untrained estimator wrapped in a Pipeline (scaling is fit on training data only)."""
    mcfg, seed = cfg["model"], cfg["random_seed"]
    if name == "linear_regression":
        estimator = LinearRegression()
    elif name == "ridge":
        estimator = Ridge(alpha=float(mcfg["ridge"]["alpha"]))
    elif name == "random_forest":
        rf = mcfg["random_forest"]
        estimator = RandomForestRegressor(
            n_estimators=int(rf["n_estimators"]), max_depth=int(rf["max_depth"]),
            min_samples_leaf=int(rf["min_samples_leaf"]), n_jobs=-1, random_state=seed)
    elif name == "xgboost":
        try:
            from xgboost import XGBRegressor
        except ImportError:
            logger.warning("xgboost is not installed; skipping that candidate.")
            return None
        xg = mcfg["xgboost"]
        estimator = XGBRegressor(
            n_estimators=int(xg["n_estimators"]), max_depth=int(xg["max_depth"]),
            learning_rate=float(xg["learning_rate"]), subsample=float(xg["subsample"]),
            colsample_bytree=float(xg["colsample_bytree"]), objective="reg:squarederror",
            random_state=seed, n_jobs=-1)
    else:
        raise ValueError(f"Unknown model candidate: {name}")
    return Pipeline([("scaler", StandardScaler()), ("model", estimator)])


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


def train_and_evaluate(X_train, y_train, X_val, y_val, X_test, y_test, cfg) -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}
    for name in cfg["model"]["candidates"]:
        estimator = build_model(name, cfg)
        if estimator is None:
            continue
        start = time.perf_counter()
        estimator.fit(X_train, y_train)
        fit_seconds = time.perf_counter() - start
        test_pred = estimator.predict(X_test)
        results[name] = {
            "model": estimator,
            "val": regression_metrics(y_val, estimator.predict(X_val)),
            "test": regression_metrics(y_test, test_pred),
            "test_predictions": test_pred,
            "fit_seconds": round(fit_seconds, 2),
        }
        logger.info("%s trained in %.1fs", name, fit_seconds)
    if not results:
        raise RuntimeError("No model candidates were trained.")
    return results


def select_best(results: dict[str, dict[str, Any]], metric: str = "MAE") -> str:
    """Select on VALIDATION metrics only, never on test."""
    key = lambda name: results[name]["val"][metric]  # noqa: E731
    return max(results, key=key) if metric.upper() == "R2" else min(results, key=key)


def comparison_table(results: dict[str, dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for name, res in results.items():
        row = {"model": name}
        row.update({f"val_{k}": round(v, 4) for k, v in res["val"].items()})
        row.update({f"test_{k}": round(v, 4) for k, v in res["test"].items()})
        row["fit_seconds"] = res["fit_seconds"]
        rows.append(row)
    return pd.DataFrame(rows).sort_values("val_MAE").reset_index(drop=True)


def permutation_importance_table(model, X_test: pd.DataFrame, y_test: pd.Series, cfg) -> pd.DataFrame:
    """Permutation importance measured as the increase in MAE on a test sample (reporting only)."""
    mcfg = cfg["model"]
    n = min(len(X_test), int(mcfg["permutation_importance_rows"]))
    sample = X_test.sample(n, random_state=cfg["random_seed"])
    result = permutation_importance(
        model, sample, y_test.loc[sample.index], n_repeats=int(mcfg["permutation_repeats"]),
        random_state=cfg["random_seed"], scoring="neg_mean_absolute_error", n_jobs=1)
    table = pd.DataFrame({
        "feature": X_test.columns,
        "importance_mae_increase": result.importances_mean,
        "importance_std": result.importances_std,
    })
    return table.sort_values("importance_mae_increase", ascending=False).reset_index(drop=True)
