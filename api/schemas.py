"""Pydantic request and response schemas for the prediction API."""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    PM10: float = Field(..., ge=0, le=2000)
    SO2: float = Field(..., ge=0, le=1000)
    NO2: float = Field(..., ge=0, le=1000)
    CO: float = Field(..., ge=0, le=50000)
    O3: float = Field(..., ge=0, le=1000)
    TEMP: float = Field(..., ge=-50, le=60)
    PRES: float = Field(..., ge=900, le=1100)
    DEWP: float = Field(..., ge=-60, le=40)
    RAIN: float = Field(..., ge=0, le=500)
    WSPM: float = Field(..., ge=0, le=60)
    hour: int = Field(..., ge=0, le=23)
    month: int = Field(..., ge=1, le=12)
    day_of_week: int = Field(..., ge=0, le=6)


class PredictionResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    prediction_pm25: float
    unit: str = "µg/m³"
    pm25_category: str
    approx_aqi: Optional[int] = None
    model_version: str
    explanation: str
    alerts: list[str]
    timestamp: str


class HealthResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    status: str
    api_version: str
    model_loaded: bool
    model_version: Optional[str] = None
    model_error: Optional[str] = None


class ModelInfoResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_name: str
    model_version: str
    target: str
    station: Optional[str] = None
    dataset: Optional[str] = None
    features: list[str]
    selection_metric: Optional[str] = None
    validation_metrics: dict[str, Any]
    test_metrics: dict[str, Any]
    trained_at: Optional[str] = None


class SampleRequestResponse(BaseModel):
    source_timestamp: str
    observed_pm25: float
    payload: dict[str, Any]


class DriftFeature(BaseModel):
    feature: str
    psi: Optional[float] = None
    status: str
    reference_mean: Optional[float] = None
    current_mean: Optional[float] = None
    mean_shift_in_std: Optional[float] = None


class DriftReportResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_version: str
    overall_status: str
    psi_warning_threshold: float
    psi_drift_threshold: float
    reference_until: str
    current_from: str
    current_to: str
    current_hours: int
    features: list[DriftFeature]


class PredictionAlert(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    timestamp: Optional[str] = None
    model_version: Optional[str] = None
    prediction: float
    alerts: list[str]


class DataOutlier(BaseModel):
    timestamp: Optional[str] = None
    pm25: float


class DataOutlierSummary(BaseModel):
    window_days: int
    total_flagged_hours: int
    flagged_hours_in_window: int
    recent: list[DataOutlier]


class AnomalyReportResponse(BaseModel):
    generated_at: str
    prediction_log_rows: int
    prediction_alert_count: int
    prediction_alerts: list[PredictionAlert]
    data_outliers: DataOutlierSummary