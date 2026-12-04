"""FastAPI prediction and monitoring service."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse

from api.schemas import (
    AnomalyReportResponse,
    DriftReportResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictionRequest,
    PredictionResponse,
    SampleRequestResponse,
)
from api.services import (
    ServiceError,
    build_anomaly_report,
    build_drift_report,
    load_processed,
)
from src.features.engineering import RAW_INPUT_COLUMNS, TARGET
from src.inference.predictor import ModelNotLoadedError, Predictor
from src.monitoring.drift import log_prediction, read_prediction_log
from src.utils.config import load_config
from src.utils.logging_utils import get_logger, setup_logging

API_VERSION = "1.0.0"
logger = get_logger(__name__)


def create_app(model_dir=None, log_path=None, processed_csv=None) -> FastAPI:
    setup_logging()
    cfg = load_config()

    model_dir = Path(model_dir) if model_dir else cfg["paths"]["model_dir"]
    log_path = Path(log_path) if log_path else cfg["paths"]["log_path"]
    processed_csv = (
        Path(processed_csv)
        if processed_csv
        else cfg["paths"]["processed_csv"]
    )

    predictor = Predictor(
        model_dir,
        z_threshold=cfg["monitoring"]["unusual_z_threshold"],
    )
    predictor.load()

    app = FastAPI(
        title="Air Quality Prediction API",
        version=API_VERSION,
        description="Predicts hourly PM2.5 and reports data drift and anomalies.",
    )

    app.state.predictor = predictor
    app.state.log_path = log_path
    app.state.processed_csv = processed_csv
    app.state.monitoring_cfg = cfg["monitoring"]
    app.state.seed = cfg["random_seed"]

    @app.middleware("http")
    async def request_logging(request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        duration_ms = (time.perf_counter() - start) * 1000

        logger.info(
            "method=%s path=%s status=%s duration_ms=%.1f",
            request.method,
            request.url.path,
            response.status_code,
            duration_ms,
        )
        return response

    @app.exception_handler(ServiceError)
    async def service_error_handler(request: Request, exc: ServiceError):
        logger.warning(
            "Request %s %s failed: %s",
            request.method,
            request.url.path,
            exc.message,
        )
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.message},
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        logger.exception(
            "Unhandled error on %s %s",
            request.method,
            request.url.path,
        )
        return JSONResponse(
            status_code=500,
            content={
                "detail": "An unexpected server error occurred. Check the API logs."
            },
        )

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health(request: Request):
        p = request.app.state.predictor

        return HealthResponse(
            status="ok" if p.is_loaded else "degraded",
            api_version=API_VERSION,
            model_loaded=p.is_loaded,
            model_version=p.model_version,
            model_error=None if p.is_loaded else p.load_error,
        )

    @app.get("/model-info", response_model=ModelInfoResponse, tags=["system"])
    def model_info(request: Request):
        p = request.app.state.predictor

        if not p.is_loaded:
            raise HTTPException(
                status_code=503,
                detail=p.load_error or "Model not loaded.",
            )

        md = p.metadata

        return ModelInfoResponse(
            model_name=md.get("model_name", "unknown"),
            model_version=md.get("model_version", "unknown"),
            target=md.get("target", TARGET),
            station=md.get("station"),
            dataset=md.get("dataset_name"),
            features=md.get("features", []),
            selection_metric=md.get("selection_metric"),
            validation_metrics=md.get("validation_metrics", {}),
            test_metrics=md.get("test_metrics", {}),
            trained_at=md.get("trained_at"),
        )

    @app.get(
        "/sample-request",
        response_model=SampleRequestResponse,
        tags=["prediction"],
    )
    def sample_request(request: Request):
        df = load_processed(request.app.state.processed_csv)

        pool = df[df["split"] == "test"] if "split" in df.columns else df

        if pool.empty:
            pool = df

        row = pool.sample(
            1,
            random_state=request.app.state.seed,
        ).iloc[0]

        payload = {
            c: (
                int(row[c])
                if c in ("hour", "month", "day_of_week")
                else float(row[c])
            )
            for c in RAW_INPUT_COLUMNS
        }

        return SampleRequestResponse(
            source_timestamp=row["timestamp"].isoformat(),
            observed_pm25=float(row[TARGET]),
            payload=payload,
        )

    @app.post(
        "/predict",
        response_model=PredictionResponse,
        tags=["prediction"],
    )
    def predict(payload: PredictionRequest, request: Request):
        p = request.app.state.predictor

        if not p.is_loaded:
            raise HTTPException(
                status_code=503,
                detail="The model is not loaded. Run the training pipeline and restart the API.",
            )

        data = payload.model_dump()

        try:
            result = p.predict(data)
        except ModelNotLoadedError as exc:
            raise HTTPException(
                status_code=503,
                detail=str(exc),
            ) from exc
        except Exception as exc:
            logger.exception("Prediction failed")
            raise HTTPException(
                status_code=500,
                detail="Prediction failed due to an internal error.",
            ) from exc

        timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")

        log_prediction(
            request.app.state.log_path,
            {
                "timestamp": timestamp,
                "model_version": p.model_version,
                "prediction": result["prediction"],
                "category": result["category"],
                "alerts_count": len(result["alerts"]),
                "alerts": " | ".join(result["alerts"]),
                "inputs_json": json.dumps(data),
            },
        )

        logger.info(
            "prediction=%.2f category=%s alerts=%d",
            result["prediction"],
            result["category"],
            len(result["alerts"]),
        )

        return PredictionResponse(
            prediction_pm25=result["prediction"],
            pm25_category=result["category"],
            approx_aqi=result["approx_aqi"],
            model_version=p.model_version or "unknown",
            explanation=result["explanation"],
            alerts=result["alerts"],
            timestamp=timestamp,
        )

    @app.get(
        "/monitor/drift",
        response_model=DriftReportResponse,
        tags=["monitoring"],
    )
    def monitor_drift(request: Request):
        p = request.app.state.predictor

        if not p.is_loaded:
            raise HTTPException(
                status_code=503,
                detail="The model is not loaded, so no drift reference exists.",
            )

        df = load_processed(request.app.state.processed_csv)

        report = build_drift_report(
            p.metadata,
            df,
            request.app.state.monitoring_cfg,
        )

        return DriftReportResponse(
            model_version=p.model_version or "unknown",
            **report,
        )

    @app.get(
        "/anomalies",
        response_model=AnomalyReportResponse,
        tags=["monitoring"],
    )
    def anomalies(
        request: Request,
        limit: int = Query(20, ge=1, le=200),
        window_days: int = Query(90, ge=1, le=3650),
    ):
        df = load_processed(request.app.state.processed_csv)
        log_df = read_prediction_log(request.app.state.log_path)

        report = build_anomaly_report(
            df,
            log_df,
            limit=limit,
            window_days=window_days,
        )

        return AnomalyReportResponse(**report)

    return app


app = create_app()