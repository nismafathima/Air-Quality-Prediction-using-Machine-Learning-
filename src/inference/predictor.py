"""Reusable inference module: loads the registered model and produces explained predictions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.features.engineering import POLLUTANT_COLS, WEATHER_COLS, build_features
from src.inference.aqi import pm25_category, pm25_to_aqi
from src.models.registry import ModelNotFoundError, load_current
from src.monitoring.drift import unusual_input_alerts
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)
MONITORED_INPUTS = POLLUTANT_COLS + WEATHER_COLS


class ModelNotLoadedError(RuntimeError):
    """Prediction requested while no model is loaded."""


class Predictor:
    def __init__(self, model_dir: str | Path, z_threshold: float = 4.0) -> None:
        self.model_dir = Path(model_dir)
        self.z_threshold = z_threshold
        self._model: Any = None
        self._metadata: dict[str, Any] = {}
        self._load_error: str | None = None

    def load(self) -> bool:
        try:
            self._model, self._metadata = load_current(self.model_dir)
            self._load_error = None
            logger.info("Loaded model %s from %s", self.model_version, self.model_dir)
        except ModelNotFoundError as exc:
            self._model, self._metadata = None, {}
            self._load_error = str(exc)
            logger.warning("Model not loaded: %s", exc)
        return self.is_loaded

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def model_version(self) -> str | None:
        return self._metadata.get("model_version")

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata

    @property
    def load_error(self) -> str | None:
        return self._load_error

    def predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not self.is_loaded:
            raise ModelNotLoadedError(self._load_error or "Model is not loaded.")
        features = build_features(pd.DataFrame([payload]))
        prediction = max(float(self._model.predict(features)[0]), 0.0)
        profile = self._metadata.get("feature_profile", {})
        alerts = unusual_input_alerts(features.iloc[0].to_dict(), profile, self.z_threshold,
                                      features=MONITORED_INPUTS)
        category = pm25_category(prediction)
        return {
            "prediction": round(prediction, 2),
            "category": category,
            "approx_aqi": pm25_to_aqi(prediction),
            "alerts": alerts,
            "explanation": self._explain(prediction, category, payload),
        }

    def _drivers(self, payload: dict[str, Any], top_n: int = 3) -> list[tuple[str, float]]:
        profile = self._metadata.get("feature_profile", {})
        scored = []
        for col in MONITORED_INPUTS:
            if col in profile:
                z = (float(payload[col]) - profile[col]["mean"]) / profile[col]["std"]
                scored.append((col, z))
        return sorted(scored, key=lambda item: abs(item[1]), reverse=True)[:top_n]

    def _explain(self, prediction: float, category: str, payload: dict[str, Any]) -> str:
        median = self._metadata.get("target_stats", {}).get("median")
        if median:
            if prediction > 1.2 * median:
                comparison = f"above the typical training level (median {median:.1f} µg/m³)"
            elif prediction < 0.8 * median:
                comparison = f"below the typical training level (median {median:.1f} µg/m³)"
            else:
                comparison = f"close to the typical training level (median {median:.1f} µg/m³)"
        else:
            comparison = "reported without a training baseline"
        text = (f"The model estimates PM2.5 at {prediction:.1f} µg/m³, {comparison}. "
                f"This falls in the '{category}' concentration band.")
        drivers = self._drivers(payload)
        if drivers:
            parts = [f"{name} ({'higher' if z > 0 else 'lower'} than usual)" for name, z in drivers]
            text += " The inputs that differ most from typical readings are " + ", ".join(parts) + "."
        text += " This is a model estimate from the measurements supplied, not an official monitoring reading."
        return text
