"""Pydantic request and response schemas for the Gridlock Day-Ahead ML Service."""

from __future__ import annotations

from datetime import date
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, model_validator


class DayForecastZoneInput(BaseModel):
    geohash: Optional[str] = None
    zone_id: Optional[int] = None
    day_d_values: List[Optional[float]] = Field(default_factory=list, max_length=96)
    day_d_minus_6_values: List[Optional[float]] = Field(default_factory=list, max_length=96)
    temperature: Optional[float] = Field(default=None, ge=-10.0, le=60.0)
    weather: Optional[str] = None
    temperatures: Optional[List[Optional[float]]] = Field(default=None, max_length=96)
    weathers: Optional[List[Optional[str]]] = Field(default=None, max_length=96)

    @model_validator(mode="after")
    def validate_zone(self) -> "DayForecastZoneInput":
        if not self.geohash and self.zone_id is None:
            raise ValueError("Must provide either geohash or zone_id.")
        return self


class DayForecastRequest(BaseModel):
    target_date: date
    zones: List[DayForecastZoneInput] = Field(..., min_length=1, max_length=50)


class DayForecastSlotPoint(BaseModel):
    slot: int
    target_ts: str
    predicted: float
    p10: float
    p90: float
    model_confidence: float
    congestion_index: float
    expert_breakdown: Dict[str, float]
    fallback_features_used: List[str]


class DayForecastZoneResult(BaseModel):
    zone_id: int
    geohash: str
    points: List[DayForecastSlotPoint]
    fallback_features_used: List[str]


class DayForecastResponse(BaseModel):
    target_date: str
    model_version: str
    model_source: str = "trained"
    issued_at: str
    fallback_features_used: List[str]
    results: List[DayForecastZoneResult]


class HealthResponse(BaseModel):
    status: str
    loaded: bool
    model_version: Optional[str] = None
    rss_mb: float
    error: Optional[str] = None


class ModelInfoResponse(BaseModel):
    model_version: str
    loaded: bool
    provisional: bool
    synthetic_only: bool
    labels: List[str]
    weeks_trained: int
    weeks_used: List[Dict[str, Any]]
    source_mix: Dict[str, Any]
    active_experts: List[str]
    blend_weights: Dict[str, float]
    post_processor_flags: Dict[str, bool]
    metrics_summary: Dict[str, Any]
    fold_stats: Dict[str, Any]
    weekday_vs_weekend: Dict[str, Any]
    interval_coverage: Dict[str, Any]
    drift_status: Dict[str, Any]
    weather_limitation: str
    confidence_formula: str
    last_daily_run_at: Optional[str] = None
    last_weekly_run_at: Optional[str] = None
    last_promotion: Optional[Dict[str, Any]] = None
    stale_pipeline_warning: bool = False
    stale_pipeline_reason: Optional[str] = None


class ReloadResponse(BaseModel):
    status: str
    model_version: str
    reloaded_at: str
