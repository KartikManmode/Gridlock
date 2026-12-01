"""Single source of truth for Gridlock feature engineering (training & serving).

All time features (hour, minute, day-of-week, weekend) are computed in
Asia/Kolkata (IST). Missing slots are never silently forward-filled; lag
imputation is explicitly flagged via `is_imputed`.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

IST = ZoneInfo("Asia/Kolkata")
MIN_DEMAND = 0.02
MAX_DEMAND = 1.00
MAX_IMPUTE_RUN_SLOTS = 4  # Max 1 hour backward fill before falling back to slot_profile

WEATHER_MAP = {
    "SUNNY": 0,
    "CLEAR": 0,
    "FOGGY": 1,
    "FOG": 1,
    "MIST": 1,
    "RAINY": 2,
    "RAIN": 2,
    "DRIZZLE": 2,
    "THUNDERSTORM": 2,
    "UNKNOWN": 3,
}

LARGE_VEHICLES_MAP = {
    "NOT ALLOWED": 0,
    "RESTRICTED": 1,
    "ALLOWED": 2,
}

ZONE_TIER_MAP = {
    "CORE CITY": 0,
    "MID-RING": 1,
    "PERIPHERY": 2,
}

# Exact ordered feature list shared identically by training and serving
FEATURE_COLUMNS: tuple[str, ...] = (
    "zone_id",
    "lat",
    "lon",
    "capacity",
    "lanes",
    "large_vehicles_code",
    "road_type_code",
    "zone_tier_code",
    "hour_sin",
    "hour_cos",
    "minute_sin",
    "minute_cos",
    "dow_sin",
    "dow_cos",
    "is_weekend",
    "is_holiday",
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_4",
    "lag_24h",
    "lag_7d",
    "slot_profile",
    "demand_velocity",
    "demand_accel",
    "rolling_mean_4",
    "is_imputed",
    "temperature",
    "weather_code",
)

# Features used by the Oracle expert (seasonal / non-short-term anchor)
ORACLE_FEATURE_COLUMNS: tuple[str, ...] = (
    "zone_id",
    "lat",
    "lon",
    "capacity",
    "lanes",
    "large_vehicles_code",
    "road_type_code",
    "zone_tier_code",
    "hour_sin",
    "hour_cos",
    "minute_sin",
    "minute_cos",
    "dow_sin",
    "dow_cos",
    "is_weekend",
    "is_holiday",
    "lag_24h",
    "lag_7d",
    "slot_profile",
    "temperature",
    "weather_code",
)


def normalize_weather(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "Unknown"
    upper = str(value).strip().upper()
    if upper in ("SUNNY", "CLEAR"):
        return "Sunny"
    if upper in ("FOGGY", "FOG", "MIST"):
        return "Foggy"
    if "RAIN" in upper or upper in ("DRIZZLE", "THUNDERSTORM"):
        return "Rainy"
    return "Unknown"


def encode_weather(value: Any) -> int:
    norm = normalize_weather(value).upper()
    return WEATHER_MAP.get(norm, 3)


def parse_ist_datetime(ts: str | datetime) -> datetime:
    if isinstance(ts, str):
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    else:
        dt = ts
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(IST)


def load_zones_metadata(zones_csv: Path) -> tuple[dict[str, dict], dict[str, int]]:
    """Load static zone attributes and deterministic road_type vocabulary."""
    zones: dict[str, dict] = {}
    road_types: set[str] = set()
    with zones_csv.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    for r in rows:
        road_types.add(r["road_type"].strip())
    road_vocab = {rt: idx for idx, rt in enumerate(sorted(road_types))}

    for r in rows:
        gh = r["geohash"].strip()
        rt = r["road_type"].strip()
        lv = r["large_vehicles"].strip().upper()
        tier = r["zone_tier"].strip().upper()
        zones[gh] = {
            "zone_id": int(r["zone_id"]),
            "geohash": gh,
            "junction_name": r["junction_name"].strip(),
            "lat": float(r["latitude"]),
            "lon": float(r["longitude"]),
            "capacity": float(r["capacity"]),
            "zone_tier": r["zone_tier"].strip(),
            "zone_tier_code": ZONE_TIER_MAP.get(tier, 0),
            "road_type": rt,
            "road_type_code": road_vocab.get(rt, 0),
            "lanes": float(r["lanes"]),
            "large_vehicles_code": LARGE_VEHICLES_MAP.get(lv, 1),
        }
    return zones, road_vocab


@dataclass
class SlotProfileStore:
    """Hierarchical historical slot baseline keyed in Asia/Kolkata."""

    by_dow_slot: dict[tuple[str, int, int], float] = field(default_factory=dict)
    by_wknd_slot: dict[tuple[str, int, int], float] = field(default_factory=dict)
    by_zone_slot: dict[tuple[str, int], float] = field(default_factory=dict)
    global_mean: float = 0.35
    use_dow_features: bool = True

    @classmethod
    def fit(cls, df: pd.DataFrame, use_dow_features: bool = True) -> "SlotProfileStore":
        """Fit strictly on training data (never test rows)."""
        store = cls(use_dow_features=use_dow_features)
        if df.empty:
            return store

        store.global_mean = float(df["demand"].mean())
        store.by_zone_slot = (
            df.groupby(["geohash", "slot_of_day"])["demand"].mean().to_dict()
        )
        if use_dow_features:
            store.by_dow_slot = (
                df.groupby(["geohash", "dow", "slot_of_day"])["demand"].mean().to_dict()
            )
            store.by_wknd_slot = (
                df.groupby(["geohash", "is_weekend", "slot_of_day"])["demand"].mean().to_dict()
            )
        return store

    def lookup(self, geohash: str, dow: int, is_weekend: int, slot_of_day: int) -> float:
        if self.use_dow_features:
            val = self.by_dow_slot.get((geohash, dow, slot_of_day))
            if val is not None:
                return float(val)
            val = self.by_wknd_slot.get((geohash, is_weekend, slot_of_day))
            if val is not None:
                return float(val)
        val = self.by_zone_slot.get((geohash, slot_of_day))
        if val is not None:
            return float(val)
        return float(self.global_mean)

    def lookup_series(
        self,
        geohashes: pd.Series,
        dows: pd.Series,
        weekends: pd.Series,
        slots: pd.Series,
    ) -> np.ndarray:
        out = np.empty(len(geohashes), dtype=np.float64)
        for i, (gh, dow, wknd, slot) in enumerate(zip(geohashes, dows, weekends, slots)):
            out[i] = self.lookup(str(gh), int(dow), int(wknd), int(slot))
        return out


def compute_time_features(dt_ist: datetime, use_dow_features: bool = True) -> dict[str, float]:
    """Compute cyclical IST time features and reserved holiday flag."""
    hour = dt_ist.hour
    minute = dt_ist.minute
    minute_of_day = hour * 60 + minute
    slot_of_day = minute_of_day // 15
    dow = dt_ist.weekday()
    is_weekend = 1.0 if dow >= 5 else 0.0

    if use_dow_features:
        dow_sin = math.sin(2.0 * math.pi * dow / 7.0)
        dow_cos = math.cos(2.0 * math.pi * dow / 7.0)
        wknd_val = is_weekend
    else:
        dow_sin = 0.0
        dow_cos = 0.0
        wknd_val = 0.0

    return {
        "hour": float(hour),
        "minute": float(minute),
        "slot_of_day": float(slot_of_day),
        "dow": float(dow),
        "hour_sin": math.sin(2.0 * math.pi * hour / 24.0),
        "hour_cos": math.cos(2.0 * math.pi * hour / 24.0),
        "minute_sin": math.sin(2.0 * math.pi * minute_of_day / 1440.0),
        "minute_cos": math.cos(2.0 * math.pi * minute_of_day / 1440.0),
        "dow_sin": dow_sin,
        "dow_cos": dow_cos,
        "is_weekend": wknd_val,
        "is_holiday": 0.0,  # Reserved for future calendar holiday integration
    }


def build_serving_feature_row(
    *,
    geohash: str,
    target_ts: str | datetime,
    zone_meta: dict[str, Any],
    slot_profile_store: SlotProfileStore,
    lags_15m: list[float | None],
    lag_24h: float | None = None,
    lag_7d: float | None = None,
    temperature: float | None = None,
    weather: str | None = None,
    use_dow_features: bool = True,
) -> tuple[dict[str, float], list[str]]:
    """Build a single feature dictionary identical in schema to training rows.

    Returns (feature_dict, fallback_features_used).
    """
    dt_ist = parse_ist_datetime(target_ts)
    t_feats = compute_time_features(dt_ist, use_dow_features=use_dow_features)
    slot_of_day = int(t_feats["slot_of_day"])
    dow = int(t_feats["dow"])
    is_wknd = 1 if dow >= 5 else 0

    slot_prof = slot_profile_store.lookup(geohash, dow, is_wknd, slot_of_day)
    fallbacks: list[str] = []

    padded_lags = list(lags_15m[:4]) + [None] * max(0, 4 - len(lags_15m))
    resolved_lags: list[float] = []
    is_imputed = 0

    for idx, val in enumerate(padded_lags):
        if val is not None and not (isinstance(val, float) and math.isnan(val)):
            resolved_lags.append(float(np.clip(val, 0.0, 1.0)))
        else:
            is_imputed = 1
            fallback_val = resolved_lags[-1] if resolved_lags else slot_prof
            resolved_lags.append(float(fallback_val))
            fallbacks.append(f"lag_{idx + 1}")

    if lag_24h is None or (isinstance(lag_24h, float) and math.isnan(lag_24h)):
        resolved_24h = slot_prof
        is_imputed = 1
        fallbacks.append("lag_24h")
    else:
        resolved_24h = float(np.clip(lag_24h, 0.0, 1.0))

    if lag_7d is None or (isinstance(lag_7d, float) and math.isnan(lag_7d)):
        resolved_7d = slot_prof
        is_imputed = 1
        fallbacks.append("lag_7d")
    else:
        resolved_7d = float(np.clip(lag_7d, 0.0, 1.0))

    l1, l2, l3, l4 = resolved_lags
    velocity = l1 - l2
    accel = velocity - (l2 - l3)
    rolling_mean = (l1 + l2 + l3 + l4) / 4.0

    temp_val = float(temperature) if temperature is not None else 26.5
    weather_code = float(encode_weather(weather))

    row = {
        "zone_id": float(zone_meta["zone_id"]),
        "lat": float(zone_meta["lat"]),
        "lon": float(zone_meta["lon"]),
        "capacity": float(zone_meta["capacity"]),
        "lanes": float(zone_meta["lanes"]),
        "large_vehicles_code": float(zone_meta["large_vehicles_code"]),
        "road_type_code": float(zone_meta["road_type_code"]),
        "zone_tier_code": float(zone_meta["zone_tier_code"]),
        "hour_sin": t_feats["hour_sin"],
        "hour_cos": t_feats["hour_cos"],
        "minute_sin": t_feats["minute_sin"],
        "minute_cos": t_feats["minute_cos"],
        "dow_sin": t_feats["dow_sin"],
        "dow_cos": t_feats["dow_cos"],
        "is_weekend": t_feats["is_weekend"],
        "is_holiday": t_feats["is_holiday"],
        "lag_1": l1,
        "lag_2": l2,
        "lag_3": l3,
        "lag_4": l4,
        "lag_24h": resolved_24h,
        "lag_7d": resolved_7d,
        "slot_profile": slot_prof,
        "demand_velocity": velocity,
        "demand_accel": accel,
        "rolling_mean_4": rolling_mean,
        "is_imputed": float(is_imputed),
        "temperature": temp_val,
        "weather_code": weather_code,
    }
    return row, fallbacks


def build_feature_matrix(df: pd.DataFrame, columns: tuple[str, ...] = FEATURE_COLUMNS) -> np.ndarray:
    """Extract ordered float32 matrix from a feature DataFrame."""
    return df[list(columns)].to_numpy(dtype=np.float32)


def extract_neural_seq_array(df: pd.DataFrame) -> np.ndarray:
    """Build [N, 20] lag sequence tensor input matching the ported neural extractor.

    For each step k in (4, 3, 2, 1):
    [lag_k, hour_sin_lag_k, hour_cos_lag_k, minute_sin_lag_k, minute_cos_lag_k].
    Uses one identical code path for both training and serving.
    """
    minute_of_day = np.round(
        (
            np.arctan2(
                df["minute_sin"].to_numpy(dtype=np.float64),
                df["minute_cos"].to_numpy(dtype=np.float64),
            )
            / (2.0 * np.pi)
            * 1440.0
        )
        % 1440.0
    ).astype(np.int64) % 1440

    blocks = []
    for k in (4, 3, 2, 1):
        lag_mod = (minute_of_day - k * 15) % 1440
        lag_hour = lag_mod // 60
        block = np.column_stack([
            df[f"lag_{k}"].to_numpy(dtype=np.float32),
            np.sin(2.0 * np.pi * lag_hour / 24.0).astype(np.float32),
            np.cos(2.0 * np.pi * lag_hour / 24.0).astype(np.float32),
            np.sin(2.0 * np.pi * lag_mod / 1440.0).astype(np.float32),
            np.cos(2.0 * np.pi * lag_mod / 1440.0).astype(np.float32),
        ])
        blocks.append(block)
    return np.hstack(blocks).astype(np.float32)
