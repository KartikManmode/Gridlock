"""FastAPI serving entrypoint for Gridlock ML Service."""

from __future__ import annotations

import hmac
import os
import resource
import sys
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, status

from app.features import IST
from app.inference import ModelPredictor
from app.model_store import load_current_predictor
from app.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictRequest,
    PredictResponse,
    ReloadResponse,
    RolloutRequest,
    RolloutResponse,
)


def get_rss_mb() -> float:
    """Measure resident set size (MB) across macOS (bytes) and Linux (KiB)."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return round(rss / (1024.0 * 1024.0), 2)
    return round(rss / 1024.0, 2)


class ServiceState:
    predictor: ModelPredictor | None = None
    drift_status: dict[str, Any] = {"drift_detected": False, "consecutive_drift_days": 0}
    load_error: str | None = None


state = ServiceState()


def reload_model_state() -> None:
    predictor, drift_status = load_current_predictor()
    state.predictor = predictor
    state.drift_status = drift_status
    state.load_error = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        reload_model_state()
        print(
            f"[ml_service] Loaded model {state.predictor.version} "
            f"(RSS={get_rss_mb():.1f} MB)"
        )
    except Exception as err:
        state.predictor = None
        state.load_error = str(err)
        print(f"[ml_service] Failed to load model at startup: {err}")
    yield


app = FastAPI(
    title="Gridlock ML Forecasting Service",
    version="1.0.0",
    lifespan=lifespan,
)


def verify_internal_key(x_internal_key: Optional[str] = Header(default=None, alias="X-Internal-Key")) -> None:
    expected = os.environ.get("ML_INTERNAL_KEY", "").strip()
    if not expected:
        if os.environ.get("ENV", "").lower() == "production":
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="ML_INTERNAL_KEY is not configured.",
            )
        return
    if not x_internal_key or not hmac.compare_digest(x_internal_key, expected):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid or missing X-Internal-Key.",
        )


def require_predictor() -> ModelPredictor:
    if state.predictor is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Model not loaded: {state.load_error or 'initializing'}",
        )
    return state.predictor


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    if state.predictor is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Model not loaded: {state.load_error or 'initializing'}",
        )
    return HealthResponse(
        status="ok",
        loaded=True,
        model_version=state.predictor.version,
        rss_mb=get_rss_mb(),
    )


@app.get("/model/info", response_model=ModelInfoResponse, dependencies=[Depends(verify_internal_key)])
def model_info() -> ModelInfoResponse:
    pred = require_predictor()
    m = pred.manifest
    return ModelInfoResponse(
        model_version=pred.version,
        loaded=True,
        labels=m.get("labels", []),
        weeks_used=m.get("weeks_used", []),
        source_mix=m.get("source_mix", {}),
        active_experts=pred.active_experts,
        blend_weights=pred.blend_weights,
        post_processor_flags=pred.pp_flags,
        metrics_summary=m.get("metrics_summary", {}),
        per_horizon_metrics=m.get("per_horizon_metrics", {}),
        drift_status=state.drift_status,
        weather_limitation=m.get(
            "weather_limitation",
            "Future target slots use requested weather/temperature or default to latest observed values.",
        ),
        confidence_formula=m.get(
            "confidence_formula",
            "clip(1.0 - (P90 - P10), 0.05, 0.99)",
        ),
    )


@app.post("/predict", response_model=PredictResponse, dependencies=[Depends(verify_internal_key)])
def predict(req: PredictRequest) -> PredictResponse:
    pred = require_predictor()
    try:
        return pred.predict_batch([req])[0]
    except ValueError as err:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(err)) from err


@app.post("/predict/batch", response_model=BatchPredictResponse, dependencies=[Depends(verify_internal_key)])
def predict_batch(req: BatchPredictRequest) -> BatchPredictResponse:
    pred = require_predictor()
    try:
        preds = pred.predict_batch(req.items)
        return BatchPredictResponse(
            model_version=pred.version,
            count=len(preds),
            predictions=preds,
        )
    except ValueError as err:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(err)) from err


@app.post("/rollout", response_model=RolloutResponse, dependencies=[Depends(verify_internal_key)])
def rollout(req: RolloutRequest) -> RolloutResponse:
    pred = require_predictor()
    try:
        return pred.rollout(req)
    except ValueError as err:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(err)) from err


@app.post("/admin/reload", response_model=ReloadResponse, dependencies=[Depends(verify_internal_key)])
def admin_reload() -> ReloadResponse:
    try:
        reload_model_state()
    except Exception as err:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Reload failed: {err}",
        ) from err
    return ReloadResponse(
        status="reloaded",
        model_version=state.predictor.version,
        reloaded_at=datetime.now(IST).isoformat(),
    )
