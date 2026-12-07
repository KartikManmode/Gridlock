"""FastAPI serving entrypoint for Gridlock Day-Ahead ML Service."""

from __future__ import annotations

import hmac
import os
import resource
import sys
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException, status

load_dotenv(Path(__file__).resolve().parents[2] / ".env", override=False)

from app.features import IST
from app.inference import ModelPredictor
from app.model_store import load_current_predictor
from app.schemas import (
    DayForecastRequest,
    DayForecastResponse,
    HealthResponse,
    ModelInfoResponse,
    ReloadResponse,
)

STALE_PIPELINE_HOURS = 36.0


def get_rss_mb() -> float:
    """Measure resident set size (MB) across macOS (bytes) and Linux (KiB)."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return round(rss / (1024.0 * 1024.0), 2)
    return round(rss / 1024.0, 2)


class ServiceState:
    predictor: ModelPredictor | None = None
    drift_status: dict[str, Any] = {"drift_detected": False, "consecutive_drift_days": 0}
    pipeline_status: dict[str, Any] = {
        "last_daily_run_at": None,
        "last_weekly_run_at": None,
        "last_promotion": None,
    }
    load_error: str | None = None


state = ServiceState()


def reload_model_state() -> None:
    predictor, drift_status, pipeline_status = load_current_predictor()
    state.predictor = predictor
    state.drift_status = drift_status
    state.pipeline_status = pipeline_status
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
        print(f"[ml_service] Failed to load model at startup (unhealthy): {err}")
    yield


app = FastAPI(
    title="Gridlock Day-Ahead ML Forecasting Service",
    version="3.0.0",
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


def compute_stale_pipeline_warning(last_daily_run_at: str | None) -> tuple[bool, str | None]:
    if not last_daily_run_at:
        return True, "No successful daily run has been recorded yet."
    try:
        dt = datetime.fromisoformat(last_daily_run_at.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        age_hours = (datetime.now(timezone.utc) - dt.astimezone(timezone.utc)).total_seconds() / 3600.0
        if age_hours > STALE_PIPELINE_HOURS:
            return True, f"Last successful daily run was {age_hours:.1f}h ago (>{STALE_PIPELINE_HOURS:.0f}h)."
        return False, None
    except Exception as err:
        return True, f"Invalid last_daily_run_at timestamp: {err}"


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
    drift_status = state.drift_status
    pipeline_status = state.pipeline_status

    if os.environ.get("MODEL_SOURCE_LOCAL", "false").lower() != "true":
        storage = None
        try:
            from registry.storage import build_storage_from_env

            storage = build_storage_from_env()
            drift_status = storage.get_drift_status()
            pipeline_status = storage.get_pipeline_status()
            state.drift_status = drift_status
            state.pipeline_status = pipeline_status
        except Exception as err:
            print(f"[ml_service] Warning: unable to refresh registry metadata: {err}")
        finally:
            if storage is not None and hasattr(storage, "client"):
                try:
                    storage.client.close()
                except Exception:
                    pass

    labels = m.get("labels", [])
    weeks_trained = int(m.get("weeks_trained", len(m.get("weeks_used", []))))
    provisional = ("provisional" in labels) or (weeks_trained < 3)
    synthetic_only = ("synthetic-only" in labels) or (
        float(m.get("source_mix", {}).get("synthetic_share", 0.0)) > 0.0
    )

    last_daily = pipeline_status.get("last_daily_run_at")
    stale_warn, stale_reason = compute_stale_pipeline_warning(last_daily)

    return ModelInfoResponse(
        model_version=pred.version,
        loaded=True,
        provisional=provisional,
        synthetic_only=synthetic_only,
        labels=labels,
        weeks_trained=weeks_trained,
        weeks_used=m.get("weeks_used", []),
        source_mix=m.get("source_mix", {}),
        active_experts=pred.active_experts,
        blend_weights=pred.blend_weights,
        post_processor_flags=pred.pp_flags,
        metrics_summary=m.get("metrics_summary", {}),
        fold_stats=m.get("fold_stats", {}),
        weekday_vs_weekend=m.get("weekday_vs_weekend", {}),
        interval_coverage=m.get("interval_coverage", {}),
        drift_status=drift_status,
        weather_limitation=m.get(
            "weather_limitation",
            "D+1 weather and temperature are unknown at forecast time; defaults to per-slot climatology unless overridden.",
        ),
        confidence_formula=m.get(
            "confidence_formula",
            "clip(1.0 - (P90 - P10), 0.05, 0.99)",
        ),
        last_daily_run_at=last_daily,
        last_weekly_run_at=pipeline_status.get("last_weekly_run_at"),
        last_promotion=pipeline_status.get("last_promotion"),
        stale_pipeline_warning=stale_warn,
        stale_pipeline_reason=stale_reason,
    )


@app.post("/forecast/day", response_model=DayForecastResponse, dependencies=[Depends(verify_internal_key)])
def forecast_day(req: DayForecastRequest) -> DayForecastResponse:
    pred = require_predictor()
    try:
        return pred.forecast_day(req)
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
