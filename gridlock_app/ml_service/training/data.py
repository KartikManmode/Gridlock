"""Weekly dataset loading, timestamp-aligned lag generation, and gap handling."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from app.features import (
    MAX_IMPUTE_RUN_SLOTS,
    SlotProfileStore,
    encode_weather,
    load_zones_metadata,
    normalize_weather,
    parse_ist_datetime,
)


def load_weekly_index(weekly_dir: Path) -> dict:
    index_path = weekly_dir / "_index.json"
    if not index_path.exists():
        raise FileNotFoundError(f"Weekly index not found: {index_path}")
    return json.loads(index_path.read_text(encoding="utf-8"))


def get_closed_weeks(
    weekly_dir: Path,
    max_weeks: int | None = None,
) -> list[dict]:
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

    # Parse timestamps in Asia/Kolkata
    dt_series = pd.to_datetime(full_df["ts"], utc=False)
    # Ensure timezone-aware in Asia/Kolkata
    if dt_series.dt.tz is None:
        dt_series = dt_series.dt.tz_localize("UTC").dt.tz_convert("Asia/Kolkata")
    else:
        dt_series = dt_series.dt.tz_convert("Asia/Kolkata")

    full_df["dt_ist"] = dt_series
    full_df["slot_idx"] = (full_df["dt_ist"].astype("int64") // 10**9 // 900).astype(np.int64)
    full_df["hour"] = full_df["dt_ist"].dt.hour.astype(np.int64)
    full_df["minute"] = full_df["dt_ist"].dt.minute.astype(np.int64)
    full_df["minute_of_day"] = full_df["hour"] * 60 + full_df["minute"]
    full_df["slot_of_day"] = (full_df["minute_of_day"] // 15).astype(np.int64)
    full_df["dow"] = full_df["dt_ist"].dt.weekday.astype(np.int64)
    full_df["is_weekend"] = (full_df["dow"] >= 5).astype(np.int64)
    full_df["is_holiday"] = 0.0

    # Attach static zone attributes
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

    full_df = full_df.sort_values(["slot_idx", "geohash"]).reset_index(drop=True)
    return full_df, zones_meta, road_vocab


def add_time_and_lag_features(
    target_df: pd.DataFrame,
    context_df: pd.DataFrame,
    slot_profile_store: SlotProfileStore,
    use_dow_features: bool = True,
) -> pd.DataFrame:
    """Compute cyclical IST time features and strictly causal timestamp-aligned lags.

    `context_df` supplies historical observed demand (including rows from earlier weeks)
    and must NOT contain any rows after `target_df`'s evaluation timestamps for causality;
    each row at `slot_idx` only reads `(geohash, slot_idx - d)` for `d >= 1`.
    Missing lags are imputed up to `MAX_IMPUTE_RUN_SLOTS` backward steps, otherwise
    falling back to `slot_profile`, with `is_imputed=1`.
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

    # Build causal lookup from context_df
    demand_lookup: dict[tuple[str, int], float] = dict(
        zip(
            zip(context_df["geohash"].astype(str), context_df["slot_idx"].astype(int)),
            context_df["demand"].astype(float),
        )
    )

    geohashes = df["geohash"].astype(str).tolist()
    slots = df["slot_idx"].astype(int).tolist()
    profiles = df["slot_profile"].astype(float).tolist()

    n = len(df)
    lag_arrays = {f"lag_{k}": np.empty(n, dtype=np.float64) for k in (1, 2, 3, 4)}
    lag_24h_arr = np.empty(n, dtype=np.float64)
    lag_7d_arr = np.empty(n, dtype=np.float64)
    imputed_arr = np.zeros(n, dtype=np.float32)

    for i, (gh, s_idx, prof) in enumerate(zip(geohashes, slots, profiles)):
        row_imputed = False
        for k in (1, 2, 3, 4):
            val = demand_lookup.get((gh, s_idx - k))
            if val is None:
                row_imputed = True
                # Bounded backward search up to MAX_IMPUTE_RUN_SLOTS
                for step in range(1, MAX_IMPUTE_RUN_SLOTS + 1):
                    cand = demand_lookup.get((gh, s_idx - k - step))
                    if cand is not None:
                        val = cand
                        break
                if val is None:
                    val = prof
            lag_arrays[f"lag_{k}"][i] = val

        v24 = demand_lookup.get((gh, s_idx - 96))
        if v24 is None:
            row_imputed = True
            v24 = prof
        lag_24h_arr[i] = v24

        v7d = demand_lookup.get((gh, s_idx - 672))
        if v7d is None:
            row_imputed = True
            v7d = prof
        lag_7d_arr[i] = v7d

        if row_imputed:
            imputed_arr[i] = 1.0

    for k in (1, 2, 3, 4):
        df[f"lag_{k}"] = lag_arrays[f"lag_{k}"]
    df["lag_24h"] = lag_24h_arr
    df["lag_7d"] = lag_7d_arr
    df["is_imputed"] = imputed_arr

    df["demand_velocity"] = df["lag_1"] - df["lag_2"]
    df["demand_accel"] = df["demand_velocity"] - (df["lag_2"] - df["lag_3"])
    df["rolling_mean_4"] = (df["lag_1"] + df["lag_2"] + df["lag_3"] + df["lag_4"]) / 4.0

    return df
