"""Single source of truth for Gridlock day-ahead (D+1) feature engineering.

Every feature for target day T uses ONLY rows with ts < T 00:00:00+05:30 (IST).
No short-term lags (lag_1..lag_4) or recursive rollout state exist.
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

# Exact ordered day-ahead feature list shared identically by training and serving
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
    "lag_24h",
    "lag_7d",
    "slot_profile",
    "day_d_mean",
    "day_d_peak",
    "day_d_last_hour_mean",
    "is_imputed",
    "temperature",
    "weather_code",
)

# Oracle expert features (seasonal anchor on lag_7d, lag_24h, slot_profile)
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
)

# Day-ahead neural context vector columns (replaces old lag_1..lag_4 sequence)
NEURAL_CONTEXT_COLUMNS: tuple[str, ...] = (
    "lag_24h",
    "lag_7d",
    "slot_profile",
    "day_d_mean",
    "day_d_peak",
    "day_d_last_hour_mean",
    "hour_sin",
    "hour_cos",
    "minute_sin",
    "minute_cos",
    "dow_sin",
    "dow_cos",
    "is_weekend",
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
        """Fit strictly on training data (ts < target day 00:00 IST)."""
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


@dataclass
class ClimatologyStore:
    """Per-slot climatological weather & temperature from recent training weeks.

    Because D+1 weather is unknown at forecast time, future slots default to
    climatological per-slot weather (mode) and temperature (mean) unless an
    explicit weather/temperature override is supplied.
    """

    temp_by_slot: dict[int, float] = field(default_factory=dict)
    weather_by_slot: dict[int, str] = field(default_factory=dict)
    default_temp: float = 25.0
    default_weather: str = "Sunny"

    @classmethod
    def fit(cls, df: pd.DataFrame) -> "ClimatologyStore":
        store = cls()
        if df.empty:
            return store

        store.default_temp = float(df["temperature"].mean())
        w_series = df["weather_norm"] if "weather_norm" in df.columns else df["weather"].map(normalize_weather)
        mode_all = w_series.mode()
        store.default_weather = str(mode_all.iloc[0]) if not mode_all.empty else "Sunny"

        store.temp_by_slot = df.groupby("slot_of_day")["temperature"].mean().to_dict()
        work = df.assign(_wn=w_series)
        for slot, grp in work.groupby("slot_of_day"):
            m = grp["_wn"].mode()
            store.weather_by_slot[int(slot)] = str(m.iloc[0]) if not m.empty else store.default_weather
        return store

    def lookup(self, slot_of_day: int) -> tuple[float, str]:
        temp = float(self.temp_by_slot.get(int(slot_of_day), self.default_temp))
        weather = str(self.weather_by_slot.get(int(slot_of_day), self.default_weather))
        return temp, weather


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
        "is_holiday": 0.0,
    }


def compute_day_d_summaries(
    day_d_values: list[float | None],
    fallback_mean: float,
) -> tuple[float, float, float, bool]:
    """Compute (day_d_mean, day_d_peak, day_d_last_hour_mean, summary_imputed)."""
    valid = [float(v) for v in day_d_values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not valid:
        return float(fallback_mean), float(fallback_mean), float(fallback_mean), True

    d_mean = float(np.mean(valid))
    d_peak = float(np.max(valid))
    last_hour = [
        float(v)
        for v in day_d_values[92:96]
        if v is not None and not (isinstance(v, float) and math.isnan(v))
    ]
    d_last_hr = float(np.mean(last_hour)) if last_hour else d_mean
    return d_mean, d_peak, d_last_hr, False


def build_serving_day_rows(
    *,
    geohash: str,
    target_date_str: str,
    zone_meta: dict[str, Any],
    slot_profile_store: SlotProfileStore,
    climatology_store: ClimatologyStore,
    day_d_values: list[float | None],
    day_d_minus_6_values: list[float | None],
    temperatures: list[float | None] | None = None,
    weathers: list[str | None] | None = None,
    use_dow_features: bool = True,
) -> tuple[list[dict[str, float]], list[str]]:
    """Build 96 aligned feature dicts for target_date_str identical to training features.

    Returns (rows_96, fallback_features_used).
    """
    padded_d = (list(day_d_values) + [None] * 96)[:96]
    padded_d6 = (list(day_d_minus_6_values) + [None] * 96)[:96]

    d_mean, d_peak, d_last_hr, sum_imputed = compute_day_d_summaries(
        padded_d, slot_profile_store.global_mean
    )

    fallbacks_set: set[str] = set()
    if sum_imputed:
        fallbacks_set.update(["day_d_mean", "day_d_peak", "day_d_last_hour_mean"])

    rows: list[dict[str, float]] = []
    base_dt = datetime.fromisoformat(f"{target_date_str}T00:00:00+05:30")
    dow = base_dt.weekday()
    is_wknd = 1 if dow >= 5 else 0

    for slot in range(96):
        h = slot // 4
        m = (slot % 4) * 15
        dt_ist = base_dt.replace(hour=h, minute=m)
        t_feats = compute_time_features(dt_ist, use_dow_features=use_dow_features)
        slot_prof = slot_profile_store.lookup(geohash, dow, is_wknd, slot)

        is_imputed = 1.0 if sum_imputed else 0.0

        raw_24h = padded_d[slot]
        if raw_24h is None or (isinstance(raw_24h, float) and math.isnan(raw_24h)):
            lag_24h = slot_prof
            is_imputed = 1.0
            fallbacks_set.add("lag_24h")
        else:
            lag_24h = float(np.clip(raw_24h, 0.0, 1.0))

        raw_7d = padded_d6[slot]
        if raw_7d is None or (isinstance(raw_7d, float) and math.isnan(raw_7d)):
            lag_7d = slot_prof
            is_imputed = 1.0
            fallbacks_set.add("lag_7d")
        else:
            lag_7d = float(np.clip(raw_7d, 0.0, 1.0))

        clim_temp, clim_weather = climatology_store.lookup(slot)
        if temperatures and slot < len(temperatures) and temperatures[slot] is not None:
            temp_val = float(temperatures[slot])
        else:
            temp_val = clim_temp
            fallbacks_set.add("climatology_temperature")

        if weathers and slot < len(weathers) and weathers[slot] is not None:
            weather_val = str(weathers[slot])
        else:
            weather_val = clim_weather
            fallbacks_set.add("climatology_weather")

        rows.append({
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
            "lag_24h": lag_24h,
            "lag_7d": lag_7d,
            "slot_profile": slot_prof,
            "day_d_mean": d_mean,
            "day_d_peak": d_peak,
            "day_d_last_hour_mean": d_last_hr,
            "is_imputed": is_imputed,
            "temperature": temp_val,
            "weather_code": float(encode_weather(weather_val)),
        })

    return rows, sorted(fallbacks_set)


def build_feature_matrix(df: pd.DataFrame, columns: tuple[str, ...] = FEATURE_COLUMNS) -> np.ndarray:
    """Extract ordered float32 matrix from a feature DataFrame."""
    return df[list(columns)].to_numpy(dtype=np.float32)


def extract_neural_context_array(df: pd.DataFrame) -> np.ndarray:
    """Build [N, len(NEURAL_CONTEXT_COLUMNS)] day-ahead context tensor."""
    return df[list(NEURAL_CONTEXT_COLUMNS)].to_numpy(dtype=np.float32)
