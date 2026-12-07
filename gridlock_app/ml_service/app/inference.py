"""Stateless day-ahead (D+1) inference engine for Gridlock."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from app.blend import (
    apply_post_processors,
    combine_predictions,
    compute_interval_and_confidence,
)
from app.features import (
    ClimatologyStore,
    IST,
    MAX_DEMAND,
    MIN_DEMAND,
    build_serving_day_rows,
    normalize_weather,
)
from app.schemas import (
    DayForecastRequest,
    DayForecastResponse,
    DayForecastSlotPoint,
    DayForecastZoneResult,
)


class ModelPredictor:
    """Wraps a loaded day-ahead model_bundle.pkl + manifest for stateless FastAPI serving."""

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
        self.climatology_store: ClimatologyStore = (
            bundle.get("climatology_store") or ClimatologyStore()
        )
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

    def forecast_day(self, req: DayForecastRequest) -> DayForecastResponse:
        target_date_str = req.target_date.isoformat()
        base_dt = datetime.fromisoformat(f"{target_date_str}T00:00:00+05:30")

        all_feature_rows: list[dict[str, float]] = []
        all_zone_metas: list[dict[str, Any]] = []
        all_weathers: list[str] = []
        all_temps: list[float] = []

        zone_metas: list[dict[str, Any]] = []
        zone_fallbacks: list[list[str]] = []
        per_zone_slot_fallbacks: list[list[list[str]]] = []
        clim_override_batches: list[tuple[int, list[dict[str, float]], list[dict[str, float]]]] = []
        weather_aware_experts = [
            name for name in ("signal", "spatial", "shock") if name in self.experts
        ]
        weather_weight_sum = sum(
            float(self.blend_weights.get(name, 0.0))
            for name in self.active_experts
            if name != "oracle"
        )

        for zi, z_in in enumerate(req.zones):
            zmeta = self.resolve_zone(z_in.geohash, z_in.zone_id)
            temps_in: list[float | None] | None = None
            if z_in.temperatures is not None:
                temps_in = [(float(v) if v is not None else None) for v in z_in.temperatures]
            elif z_in.temperature is not None:
                temps_in = [float(z_in.temperature)] * 96

            weathers_in: list[str | None] | None = None
            if z_in.weathers is not None:
                weathers_in = [
                    (normalize_weather(v) if v is not None else None)
                    for v in z_in.weathers
                ]
            elif z_in.weather is not None:
                weathers_in = [normalize_weather(z_in.weather)] * 96

            rows_96, fb_zone = build_serving_day_rows(
                geohash=zmeta["geohash"],
                target_date_str=target_date_str,
                zone_meta=zmeta,
                slot_profile_store=self.slot_profile_store,
                climatology_store=self.climatology_store,
                day_d_values=z_in.day_d_values,
                day_d_minus_6_values=z_in.day_d_minus_6_values,
                temperatures=temps_in,
                weathers=weathers_in,
                use_dow_features=self.use_dow_features,
            )

            has_weather_override = (temps_in is not None) or (weathers_in is not None)
            if has_weather_override and weather_weight_sum < 1e-6 and weather_aware_experts:
                clim_rows_96, _ = build_serving_day_rows(
                    geohash=zmeta["geohash"],
                    target_date_str=target_date_str,
                    zone_meta=zmeta,
                    slot_profile_store=self.slot_profile_store,
                    climatology_store=self.climatology_store,
                    day_d_values=z_in.day_d_values,
                    day_d_minus_6_values=z_in.day_d_minus_6_values,
                    temperatures=None,
                    weathers=None,
                    use_dow_features=self.use_dow_features,
                )
                clim_override_batches.append((zi, rows_96, clim_rows_96))

            zone_metas.append(zmeta)
            zone_fallbacks.append(fb_zone)
            slot_fbs: list[list[str]] = []

            for slot, frow in enumerate(rows_96):
                clim_temp, clim_weather = self.climatology_store.lookup(slot)
                w_used = (
                    weathers_in[slot]
                    if weathers_in and slot < len(weathers_in) and weathers_in[slot] is not None
                    else clim_weather
                )
                t_used = (
                    float(temps_in[slot])
                    if temps_in and slot < len(temps_in) and temps_in[slot] is not None
                    else clim_temp
                )
                sf: list[str] = []
                if not z_in.day_d_values or slot >= len(z_in.day_d_values) or z_in.day_d_values[slot] is None:
                    sf.append("lag_24h")
                if not z_in.day_d_minus_6_values or slot >= len(z_in.day_d_minus_6_values) or z_in.day_d_minus_6_values[slot] is None:
                    sf.append("lag_7d")
                if not temps_in or slot >= len(temps_in) or temps_in[slot] is None:
                    sf.append("climatology_temperature")
                if not weathers_in or slot >= len(weathers_in) or weathers_in[slot] is None:
                    sf.append("climatology_weather")
                slot_fbs.append(sf)

                all_feature_rows.append(frow)
                all_zone_metas.append(zmeta)
                all_weathers.append(w_used)
                all_temps.append(t_used)

            per_zone_slot_fallbacks.append(slot_fbs)

        preds, exp_preds = self._predict_rows_batch(
            all_feature_rows, all_zone_metas, all_weathers, all_temps
        )

        # When weather/temperature is explicitly overridden in What-If queries and the
        # active blend assigns ~0 weight to weather-aware experts (oracle-only blend),
        # apply the mean learned weather response delta from trained weather-aware experts.
        if clim_override_batches and weather_aware_experts:
            preds = preds.copy()
            for zi, over_rows, clim_rows in clim_override_batches:
                df_over = pd.DataFrame(over_rows)
                df_clim = pd.DataFrame(clim_rows)
                deltas = [
                    self.experts[name].predict(df_over) - self.experts[name].predict(df_clim)
                    for name in weather_aware_experts
                ]
                mean_delta = np.mean(deltas, axis=0)
                start_idx = zi * 96
                end_idx = start_idx + 96
                preds[start_idx:end_idx] = np.clip(
                    preds[start_idx:end_idx] + mean_delta, MIN_DEMAND, MAX_DEMAND
                )

        results: list[DayForecastZoneResult] = []
        union_fallbacks: set[str] = set()
        row_offset = 0

        for zi, zmeta in enumerate(zone_metas):
            union_fallbacks.update(zone_fallbacks[zi])
            points: list[DayForecastSlotPoint] = []
            for slot in range(96):
                idx = row_offset + slot
                pred_val = round(float(preds[idx]), 4)
                hour = slot // 4
                p10, p90, conf = compute_interval_and_confidence(
                    pred_val, hour, self.interval_quantiles
                )
                target_dt = base_dt.replace(hour=hour, minute=(slot % 4) * 15)
                points.append(
                    DayForecastSlotPoint(
                        slot=slot,
                        target_ts=target_dt.isoformat(),
                        predicted=pred_val,
                        p10=p10,
                        p90=p90,
                        model_confidence=conf,
                        congestion_index=round(pred_val * 100.0, 2),
                        expert_breakdown={
                            name: round(float(exp_preds[name][idx]), 4)
                            for name in self.active_experts
                        },
                        fallback_features_used=per_zone_slot_fallbacks[zi][slot],
                    )
                )
            row_offset += 96
            results.append(
                DayForecastZoneResult(
                    zone_id=int(zmeta["zone_id"]),
                    geohash=zmeta["geohash"],
                    points=points,
                    fallback_features_used=zone_fallbacks[zi],
                )
            )

        return DayForecastResponse(
            target_date=target_date_str,
            model_version=self.version,
            model_source="trained",
            issued_at=datetime.now(IST).isoformat(),
            fallback_features_used=sorted(union_fallbacks),
            results=results,
        )
