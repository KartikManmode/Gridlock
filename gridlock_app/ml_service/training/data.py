"""Weekly dataset loading and strictly causal day-ahead (D+1) feature assembly."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from app.features import (
    ClimatologyStore,
    SlotProfileStore,
    compute_day_d_summaries,
    encode_weather,
    load_zones_metadata,
    normalize_weather,
)


def load_weekly_index(weekly_dir: Path) -> dict:
    index_path = weekly_dir / "_index.json"
    if not index_path.exists():
        raise FileNotFoundError(f"Weekly index not found: {index_path}")
    return json.loads(index_path.read_text(encoding="utf-8"))


def get_closed_weeks(weekly_dir: Path, max_weeks: int | None = None) -> list[dict]:
    """Return closed week metadata entries sorted chronologically."""
    index_data = load_weekly_index(weekly_dir)
    closed = [w for w in index_data.get("weeks", []) if w.get("status") == "closed"]
    closed.sort(key=lambda w: w["week"])
    if max_weeks is not None and max_weeks > 0:
        closed = closed[-max_weeks:]
    return closed


def load_weeks_dataframe(
    weekly_dir: Path,
    zones_csv: Path,
    week_labels: list[str] | None = None,
    closed_only: bool = True,
) -> tuple[pd.DataFrame, dict[str, dict], dict[str, int]]:
    """Load canonical weekly CSVs and attach static zone attributes + IST calendar fields."""
    zones_meta, road_vocab = load_zones_metadata(zones_csv)
    index_data = load_weekly_index(weekly_dir)
    entries = index_data.get("weeks", [])
    if closed_only:
        entries = [w for w in entries if w.get("status") == "closed"]
    if week_labels is not None:
        allowed = set(week_labels)
        entries = [w for w in entries if w["week"] in allowed]
    entries = sorted(entries, key=lambda w: w["week"])

    if not entries:
        raise ValueError("No matching weekly CSV files found.")

    frames = []
    for entry in entries:
        csv_path = weekly_dir / entry["file"]
        df = pd.read_csv(csv_path)
        df["week"] = entry["week"]
        frames.append(df)

    full_df = pd.concat(frames, ignore_index=True)

    dt_series = pd.to_datetime(full_df["ts"], utc=False)
    if dt_series.dt.tz is None:
        dt_series = dt_series.dt.tz_localize("UTC").dt.tz_convert("Asia/Kolkata")
    else:
        dt_series = dt_series.dt.tz_convert("Asia/Kolkata")

    full_df["dt_ist"] = dt_series
    full_df["date_ist"] = full_df["dt_ist"].dt.strftime("%Y-%m-%d")
    epoch_date = date(1970, 1, 1)
    full_df["day_idx"] = full_df["dt_ist"].dt.date.map(lambda d: (d - epoch_date).days).astype(np.int64)
    full_df["hour"] = full_df["dt_ist"].dt.hour.astype(np.int64)
    full_df["minute"] = full_df["dt_ist"].dt.minute.astype(np.int64)
    full_df["minute_of_day"] = full_df["hour"] * 60 + full_df["minute"]
    full_df["slot_of_day"] = (full_df["minute_of_day"] // 15).astype(np.int64)
    full_df["dow"] = full_df["dt_ist"].dt.weekday.astype(np.int64)
    full_df["is_weekend"] = (full_df["dow"] >= 5).astype(np.int64)
    full_df["is_holiday"] = 0.0

    for col in (
        "zone_id",
        "lat",
        "lon",
        "capacity",
        "lanes",
        "large_vehicles_code",
        "road_type_code",
        "zone_tier_code",
        "zone_tier",
    ):
        full_df[col] = full_df["geohash"].map(lambda g, c=col: zones_meta[g][c])

    full_df["weather_norm"] = full_df["weather"].map(normalize_weather)
    full_df["weather_code"] = full_df["weather_norm"].map(encode_weather).astype(np.float32)
    full_df["temperature"] = full_df["temperature"].astype(np.float32)
    full_df["demand"] = full_df["demand"].clip(0.0, 1.0).astype(np.float64)

    full_df = full_df.sort_values(["day_idx", "slot_of_day", "geohash"]).reset_index(drop=True)
    return full_df, zones_meta, road_vocab


def add_day_ahead_features(
    target_df: pd.DataFrame,
    context_df: pd.DataFrame,
    slot_profile_store: SlotProfileStore,
    climatology_store: ClimatologyStore,
    *,
    use_dow_features: bool = True,
    use_climatology_weather: bool = False,
) -> pd.DataFrame:
    """Build strictly causal day-ahead features for every row in `target_df`.

    For any target row on IST `day_idx = T`, ONLY rows in `context_df` with
    `day_idx < T` (i.e. ts < T 00:00:00+05:30) are visible.
    """
    df = target_df.copy()

    df["hour_sin"] = np.sin(2.0 * np.pi * df["hour"] / 24.0)
    df["hour_cos"] = np.cos(2.0 * np.pi * df["hour"] / 24.0)
    df["minute_sin"] = np.sin(2.0 * np.pi * df["minute_of_day"] / 1440.0)
    df["minute_cos"] = np.cos(2.0 * np.pi * df["minute_of_day"] / 1440.0)

    if use_dow_features:
        df["dow_sin"] = np.sin(2.0 * np.pi * df["dow"] / 7.0)
        df["dow_cos"] = np.cos(2.0 * np.pi * df["dow"] / 7.0)
        df["is_weekend"] = (df["dow"] >= 5).astype(np.float32)
    else:
        df["dow_sin"] = 0.0
        df["dow_cos"] = 0.0
        df["is_weekend"] = 0.0

    df["slot_profile"] = slot_profile_store.lookup_series(
        df["geohash"], df["dow"], df["is_weekend"], df["slot_of_day"]
    )

    # Index context_df by (geohash, day_idx) -> 96-slot array
    day_arrays: dict[tuple[str, int], list[float | None]] = {}
    for gh, d_idx, slot, dem in zip(
        context_df["geohash"].astype(str),
        context_df["day_idx"].astype(int),
        context_df["slot_of_day"].astype(int),
        context_df["demand"].astype(float),
    ):
        key = (gh, d_idx)
        arr = day_arrays.get(key)
        if arr is None:
            arr = [None] * 96
            day_arrays[key] = arr
        arr[slot] = dem

    # Precompute day-D summaries per (geohash, day_idx)
    summary_cache: dict[tuple[str, int], tuple[float, float, float, bool]] = {}

    def get_day_summary(gh: str, d_idx: int) -> tuple[float, float, float, bool]:
        key = (gh, d_idx)
        if key not in summary_cache:
            arr = day_arrays.get(key)
            if arr is None:
                summary_cache[key] = (
                    slot_profile_store.global_mean,
                    slot_profile_store.global_mean,
                    slot_profile_store.global_mean,
                    True,
                )
            else:
                summary_cache[key] = compute_day_d_summaries(arr, slot_profile_store.global_mean)
        return summary_cache[key]

    n = len(df)
    lag_24h = np.empty(n, dtype=np.float64)
    lag_7d = np.empty(n, dtype=np.float64)
    same_wkd_4w = np.empty(n, dtype=np.float64)
    day_d_mean = np.empty(n, dtype=np.float64)
    day_d_peak = np.empty(n, dtype=np.float64)
    day_d_last_hr = np.empty(n, dtype=np.float64)
    is_imputed = np.zeros(n, dtype=np.float32)

    geohashes = df["geohash"].astype(str).tolist()
    day_indices = df["day_idx"].astype(int).tolist()
    slots = df["slot_of_day"].astype(int).tolist()
    profiles = df["slot_profile"].astype(float).tolist()

    for i, (gh, t_day, slot, prof) in enumerate(zip(geohashes, day_indices, slots, profiles)):
        imputed = False

        arr_d = day_arrays.get((gh, t_day - 1))
        v24 = arr_d[slot] if arr_d is not None else None
        if v24 is None:
            v24 = prof
            imputed = True
        lag_24h[i] = v24

        arr_d6 = day_arrays.get((gh, t_day - 7))
        v7d = arr_d6[slot] if arr_d6 is not None else None
        if v7d is None:
            v7d = prof
            imputed = True
        lag_7d[i] = v7d

        # 4-week same-weekday baseline (strictly < T)
        w4_vals = []
        for wk_back in (7, 14, 21, 28):
            arr_w = day_arrays.get((gh, t_day - wk_back))
            if arr_w is not None and arr_w[slot] is not None:
                w4_vals.append(arr_w[slot])
        same_wkd_4w[i] = float(np.mean(w4_vals)) if w4_vals else prof

        d_m, d_p, d_lh, sum_imp = get_day_summary(gh, t_day - 1)
        day_d_mean[i] = d_m
        day_d_peak[i] = d_p
        day_d_last_hr[i] = d_lh
        if sum_imp:
            imputed = True

        if imputed:
            is_imputed[i] = 1.0

    df["lag_24h"] = lag_24h
    df["lag_7d"] = lag_7d
    df["same_weekday_4w_mean"] = same_wkd_4w
    df["day_d_mean"] = day_d_mean
    df["day_d_peak"] = day_d_peak
    df["day_d_last_hour_mean"] = day_d_last_hr
    df["is_imputed"] = is_imputed

    if use_climatology_weather:
        clim_temps = np.empty(n, dtype=np.float32)
        clim_wea_norm = []
        clim_wea_codes = np.empty(n, dtype=np.float32)
        for i, slot in enumerate(slots):
            ct, cw = climatology_store.lookup(slot)
            clim_temps[i] = ct
            clim_wea_norm.append(cw)
            clim_wea_codes[i] = float(encode_weather(cw))
        df["temperature"] = clim_temps
        df["weather_norm"] = clim_wea_norm
        df["weather_code"] = clim_wea_codes

    return df
