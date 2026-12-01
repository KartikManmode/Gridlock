"""Stateless batch and recursive rollout inference engine for Gridlock."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from app.blend import (
    apply_post_processors,
    combine_predictions,
    compute_interval_and_confidence,
)
from app.features import (
    IST,
    MAX_DEMAND,
    MIN_DEMAND,
    build_serving_feature_row,
    encode_weather,
    normalize_weather,
    parse_ist_datetime,
)
from app.schemas import (
    PredictRequest,
    PredictResponse,
    RolloutRequest,
    RolloutResponse,
    RolloutStepPoint,
    RolloutZoneResult,
)


class ModelPredictor:
    """Wraps a loaded model_bundle.pkl + manifest for stateless FastAPI serving."""

    def __init__(self, bundle: dict[str, Any], manifest: dict[str, Any]):
        self.bundle = bundle
        self.manifest = manifest
        self.version: str = bundle["version"]
        self.experts: dict[str, Any] = bundle["experts"]
        self.active_experts: list[str] = bundle["active_experts"]
        self.blend_weights: dict[str, float] = bundle["blend_weights"]
        self.pp_flags: dict[str, bool] = bundle["post_processor_flags"]
        self.interval_quantiles: dict[str, dict[str, float]] = bundle["interval_quantiles"]
        self.slot_profile_store = bundle["slot_profile_store"]
        self.zones_meta: dict[str, dict[str, Any]] = bundle["zones_meta"]
        self.use_dow_features: bool = bool(bundle.get("use_dow_features", True))

        self.zone_by_id: dict[int, dict[str, Any]] = {
            int(meta["zone_id"]): meta for meta in self.zones_meta.values()
        }

    def resolve_zone(self, geohash: str | None, zone_id: int | None) -> dict[str, Any]:
        if geohash:
            gh = geohash.strip()
            if gh in self.zones_meta:
                return self.zones_meta[gh]
            raise ValueError(f"Unknown geohash '{gh}'.")
        if zone_id is not None:
            zid = int(zone_id)
            if zid in self.zone_by_id:
                return self.zone_by_id[zid]
            raise ValueError(f"Unknown zone_id '{zid}'.")
        raise ValueError("Must provide geohash or zone_id.")

    @staticmethod
    def resolve_target_and_horizon(req: PredictRequest) -> tuple[datetime, datetime, int]:
        as_of_ist = parse_ist_datetime(req.as_of_ts)
        if req.target_ts is not None:
            target_ist = parse_ist_datetime(req.target_ts)
            if req.horizon_slots is not None:
                horizon = int(req.horizon_slots)
            else:
                diff_slots = round((target_ist - as_of_ist).total_seconds() / 900.0)
                horizon = max(1, min(96, diff_slots))
        else:
            horizon = int(req.horizon_slots or 1)
            target_ist = as_of_ist + timedelta(minutes=15 * horizon)
        return as_of_ist, target_ist, horizon

    def _predict_rows_batch(
        self,
        feature_rows: list[dict[str, float]],
        zone_metas: list[dict[str, Any]],
        weathers: list[str],
        temperatures: list[float],
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        df = pd.DataFrame(feature_rows)
        exp_preds = {
            name: self.experts[name].predict(df) for name in self.active_experts
        }
        blended = combine_predictions(exp_preds, self.blend_weights)
        adjusted = apply_post_processors(
            blended,
            np.array([m["zone_tier"] for m in zone_metas]),
            np.array(weathers),
            np.array(temperatures, dtype=np.float64),
            np.array([m["capacity"] for m in zone_metas], dtype=np.float64),
            self.pp_flags,
        )
        return np.clip(adjusted, MIN_DEMAND, MAX_DEMAND), exp_preds

    def predict_batch(self, requests: list[PredictRequest]) -> list[PredictResponse]:
        # Fast vectorized path when all items are single-step (horizon == 1)
        resolved = [self.resolve_target_and_horizon(r) for r in requests]
        if all(h == 1 for _, _, h in resolved):
            feature_rows: list[dict[str, float]] = []
            fallbacks_list: list[list[str]] = []
            zone_metas: list[dict[str, Any]] = []
            weathers: list[str] = []
            temps: list[float] = []

            for req, (_, target_ist, _) in zip(requests, resolved):
                zmeta = self.resolve_zone(req.geohash, req.zone_id)
                temp_val = float(req.temperature) if req.temperature is not None else 26.5
                weather_norm = normalize_weather(req.weather)
                frow, fb = build_serving_feature_row(
                    geohash=zmeta["geohash"],
                    target_ts=target_ist,
                    zone_meta=zmeta,
                    slot_profile_store=self.slot_profile_store,
                    lags_15m=req.lags_15m,
                    lag_24h=req.lag_24h,
                    lag_7d=req.lag_7d,
                    temperature=temp_val,
                    weather=weather_norm,
                    use_dow_features=self.use_dow_features,
                )
                feature_rows.append(frow)
                fallbacks_list.append(fb)
                zone_metas.append(zmeta)
                weathers.append(weather_norm)
                temps.append(temp_val)

            preds, exp_preds = self._predict_rows_batch(feature_rows, zone_metas, weathers, temps)
            responses: list[PredictResponse] = []
            for idx, (req, (as_of_ist, target_ist, horizon)) in enumerate(zip(requests, resolved)):
                pred_val = round(float(preds[idx]), 4)
                p10, p90, conf = compute_interval_and_confidence(
                    pred_val, horizon, self.interval_quantiles
                )
                zmeta = zone_metas[idx]
                responses.append(
                    PredictResponse(
                        zone_id=int(zmeta["zone_id"]),
                        geohash=zmeta["geohash"],
                        as_of_ts=as_of_ist.isoformat(),
                        target_ts=target_ist.isoformat(),
                        horizon_slots=horizon,
                        predicted_demand=pred_val,
                        p10=p10,
                        p90=p90,
                        model_confidence=conf,
                        congestion_index=round(pred_val * 100.0, 2),
                        model_version=self.version,
                        model_source="trained",
                        expert_breakdown={
                            name: round(float(exp_preds[name][idx]), 4)
                            for name in self.active_experts
                        },
                        fallback_features_used=fallbacks_list[idx],
                    )
                )
            return responses

        # Multi-horizon requests: run recursive rollout per request to its target horizon
        responses = []
        for req, (as_of_ist, target_ist, horizon) in zip(requests, resolved):
            zmeta = self.resolve_zone(req.geohash, req.zone_id)
            lag_24h_series = req.lag_24h_series or ([None] * (horizon - 1) + [req.lag_24h])
            lag_7d_series = req.lag_7d_series or ([None] * (horizon - 1) + [req.lag_7d])
            roll_res = self.rollout(
                RolloutRequest(
                    as_of_ts=as_of_ist,
                    horizon_slots=horizon,
                    zones=[
                        {
                            "geohash": zmeta["geohash"],
                            "zone_id": int(zmeta["zone_id"]),
                            "lags_15m": req.lags_15m,
                            "lag_24h_series": lag_24h_series,
                            "lag_7d_series": lag_7d_series,
                            "temperature": req.temperature,
                            "weather": req.weather,
                        }
                    ],
                )
            )
            last_pt = roll_res.results[0].points[-1]
            responses.append(
                PredictResponse(
                    zone_id=int(zmeta["zone_id"]),
                    geohash=zmeta["geohash"],
                    as_of_ts=as_of_ist.isoformat(),
                    target_ts=target_ist.isoformat(),
                    horizon_slots=horizon,
                    predicted_demand=last_pt.predicted_demand,
                    p10=last_pt.p10,
                    p90=last_pt.p90,
                    model_confidence=last_pt.model_confidence,
                    congestion_index=last_pt.congestion_index,
                    model_version=self.version,
                    model_source="trained",
                    expert_breakdown=last_pt.expert_breakdown,
                    fallback_features_used=last_pt.fallback_features_used,
                )
            )
        return responses

    def rollout(self, req: RolloutRequest) -> RolloutResponse:
        as_of_ist = parse_ist_datetime(req.as_of_ts)
        horizon = int(req.horizon_slots)
        zone_metas = [self.resolve_zone(z.geohash, z.zone_id) for z in req.zones]
        n_zones = len(zone_metas)

        # Track recursive lag buffer per zone [lag_1, lag_2, lag_3, lag_4]
        lag_buffers: list[list[float | None]] = [
            list(z.lags_15m[:4]) + [None] * max(0, 4 - len(z.lags_15m))
            for z in req.zones
        ]
        zone_points: list[list[RolloutStepPoint]] = [[] for _ in range(n_zones)]

        for step in range(1, horizon + 1):
            target_ist = as_of_ist + timedelta(minutes=15 * step)
            target_iso = target_ist.isoformat()

            feature_rows: list[dict[str, float]] = []
            fallbacks_list: list[list[str]] = []
            step_weathers: list[str] = []
            step_temps: list[float] = []

            for zi, (z_in, zmeta) in enumerate(zip(req.zones, zone_metas)):
                l24 = (
                    z_in.lag_24h_series[step - 1]
                    if z_in.lag_24h_series and step - 1 < len(z_in.lag_24h_series)
                    else None
                )
                l7d = (
                    z_in.lag_7d_series[step - 1]
                    if z_in.lag_7d_series and step - 1 < len(z_in.lag_7d_series)
                    else None
                )
                temp_val = (
                    z_in.temperatures[step - 1]
                    if z_in.temperatures and step - 1 < len(z_in.temperatures) and z_in.temperatures[step - 1] is not None
                    else (z_in.temperature if z_in.temperature is not None else 26.5)
                )
                weather_raw = (
                    z_in.weathers[step - 1]
                    if z_in.weathers and step - 1 < len(z_in.weathers) and z_in.weathers[step - 1] is not None
                    else z_in.weather
                )
                weather_norm = normalize_weather(weather_raw)

                frow, fb = build_serving_feature_row(
                    geohash=zmeta["geohash"],
                    target_ts=target_ist,
                    zone_meta=zmeta,
                    slot_profile_store=self.slot_profile_store,
                    lags_15m=lag_buffers[zi],
                    lag_24h=l24,
                    lag_7d=l7d,
                    temperature=float(temp_val),
                    weather=weather_norm,
                    use_dow_features=self.use_dow_features,
                )
                feature_rows.append(frow)
                fallbacks_list.append(fb)
                step_weathers.append(weather_norm)
                step_temps.append(float(temp_val))

            preds, exp_preds = self._predict_rows_batch(
                feature_rows, zone_metas, step_weathers, step_temps
            )

            for zi in range(n_zones):
                pred_val = round(float(preds[zi]), 4)
                p10, p90, conf = compute_interval_and_confidence(
                    pred_val, step, self.interval_quantiles
                )
                zone_points[zi].append(
                    RolloutStepPoint(
                        step=step,
                        target_ts=target_iso,
                        predicted_demand=pred_val,
                        p10=p10,
                        p90=p90,
                        model_confidence=conf,
                        congestion_index=round(pred_val * 100.0, 2),
                        expert_breakdown={
                            name: round(float(exp_preds[name][zi]), 4)
                            for name in self.active_experts
                        },
                        fallback_features_used=fallbacks_list[zi],
                    )
                )
                # Shift recursive lag buffer: new lag_1 = pred_val
                prev = lag_buffers[zi]
                lag_buffers[zi] = [pred_val, prev[0], prev[1], prev[2]]

        results = [
            RolloutZoneResult(
                zone_id=int(zmeta["zone_id"]),
                geohash=zmeta["geohash"],
                points=zone_points[zi],
            )
            for zi, zmeta in enumerate(zone_metas)
        ]

        return RolloutResponse(
            model_version=self.version,
            model_source="trained",
            as_of_ts=as_of_ist.isoformat(),
            horizon_slots=horizon,
            results=results,
        )
