"""Pydantic request and response schemas for the Gridlock FastAPI ML service."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, model_validator


class PredictRequest(BaseModel):
    geohash: Optional[str] = None
    zone_id: Optional[int] = None
    as_of_ts: datetime
    target_ts: Optional[datetime] = None
    horizon_slots: Optional[int] = Field(default=None, ge=1, le=96)
    lags_15m: List[Optional[float]] = Field(default_factory=list, max_length=4)
    lag_24h: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    lag_7d: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    lag_24h_series: Optional[List[Optional[float]]] = None
    lag_7d_series: Optional[List[Optional[float]]] = None
    temperature: Optional[float] = Field(default=None, ge=-10.0, le=60.0)
    weather: Optional[str] = None

    @model_validator(mode="after")
    def validate_zone_and_target(self) -> "PredictRequest":
        if not self.geohash and self.zone_id is None:
            raise ValueError("Must provide either geohash or zone_id.")
        if self.target_ts is None and self.horizon_slots is None:
            self.horizon_slots = 1
        return self


class PredictResponse(BaseModel):
    zone_id: int
    geohash: str
    as_of_ts: str
    target_ts: str
    horizon_slots: int
    predicted_demand: float
    p10: float
    p90: float
    model_confidence: float
    congestion_index: float
    model_version: str
    model_source: str = "trained"
    expert_breakdown: Dict[str, float]
    fallback_features_used: List[str]


class BatchPredictRequest(BaseModel):
    items: List[PredictRequest] = Field(..., min_length=1, max_length=100)


class BatchPredictResponse(BaseModel):
    model_version: str
    count: int
    predictions: List[PredictResponse]


class RolloutZoneInput(BaseModel):
    geohash: Optional[str] = None
    zone_id: Optional[int] = None
    lags_15m: List[Optional[float]] = Field(default_factory=list, max_length=4)
    lag_24h_series: Optional[List[Optional[float]]] = None
    lag_7d_series: Optional[List[Optional[float]]] = None
    temperature: Optional[float] = Field(default=None, ge=-10.0, le=60.0)
    weather: Optional[str] = None
    temperatures: Optional[List[Optional[float]]] = None
    weathers: Optional[List[Optional[str]]] = None

    @model_validator(mode="after")
    def validate_zone(self) -> "RolloutZoneInput":
        if not self.geohash and self.zone_id is None:
            raise ValueError("Must provide either geohash or zone_id.")
        return self


class RolloutRequest(BaseModel):
    as_of_ts: datetime
    horizon_slots: int = Field(default=96, ge=1, le=96)
    zones: List[RolloutZoneInput] = Field(..., min_length=1, max_length=50)


class RolloutStepPoint(BaseModel):
    step: int
    target_ts: str
    predicted_demand: float
    p10: float
    p90: float
    model_confidence: float
    congestion_index: float
    expert_breakdown: Dict[str, float]
    fallback_features_used: List[str]


class RolloutZoneResult(BaseModel):
    zone_id: int
    geohash: str
    points: List[RolloutStepPoint]


class RolloutResponse(BaseModel):
    model_version: str
    model_source: str = "trained"
    as_of_ts: str
    horizon_slots: int
    results: List[RolloutZoneResult]


class HealthResponse(BaseModel):
    status: str
    loaded: bool
    model_version: Optional[str] = None
    rss_mb: float


class ModelInfoResponse(BaseModel):
    model_version: str
    loaded: bool
    labels: List[str]
    weeks_used: List[Dict[str, Any]]
    source_mix: Dict[str, Any]
    active_experts: List[str]
    blend_weights: Dict[str, float]
    post_processor_flags: Dict[str, bool]
    metrics_summary: Dict[str, Any]
    per_horizon_metrics: Dict[str, Any]
    drift_status: Dict[str, Any]
    weather_limitation: str
    confidence_formula: str


class ReloadResponse(BaseModel):
    status: str
    model_version: str
    reloaded_at: str
