"""Daily scheduled job (~00:30 IST): validate day D actuals, evaluate official
D forecast, issue & store official D+1 forecast, export CSV, and update drift state.

Does NOT retrain models.

Usage (from gridlock_app/ml_service):
    python -m jobs.daily [--date YYYY-MM-DD] [--catch-up]
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.error
import urllib.request
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np

from app.blend import horizon_bucket
from app.features import IST, MAX_DEMAND, MIN_DEMAND
from jobs.export_week import export_week, resolve_database_url
from registry.storage import ModelRegistryStorage, build_storage_from_env

DRIFT_MAE_MULTIPLIER = 1.5
DRIFT_CONSECUTIVE_DAYS = 3
SLOTS_PER_DAY = 96
DEGRADED_COMPLETENESS_THRESHOLD = 0.95
BASELINE_DEFAULT_DEMAND = 0.35
BASELINE_INTERVAL_HALF = 0.08
BASELINE_CONFIDENCE = 0.50


def validate_daily_readings(
    records: list[dict[str, Any]],
    *,
    expected_zones: int | None = None,
) -> dict[str, Any]:
    """Validate day D's sensor readings for out-of-range demand or off-grid timestamps."""
    invalid_rows = []
    valid_pairs: set[tuple[str, str]] = set()
    valid_count = 0
    for rec in records:
        ts = rec["recorded_at"]
        if isinstance(ts, str):
            ts = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        ts_ist = ts.astimezone(IST)
        cap = max(1, int(rec["capacity"]))
        vc = int(rec["vehicle_count"])
        demand = vc / cap

        if ts_ist.minute % 15 != 0 or ts_ist.second != 0:
            invalid_rows.append({"geohash": rec["geohash"], "ts": ts_ist.isoformat(), "reason": "off_15m_grid"})
        elif demand < 0.0 or demand > 1.0:
            invalid_rows.append({"geohash": rec["geohash"], "ts": ts_ist.isoformat(), "reason": "out_of_range_demand"})
        else:
            valid_count += 1
            valid_pairs.add((str(rec["geohash"]), ts_ist.isoformat()))

    expected_slots = (expected_zones * SLOTS_PER_DAY) if expected_zones else None
    completeness = (
        round(len(valid_pairs) / max(1, expected_slots), 4)
        if expected_slots is not None
        else None
    )
    input_quality = (
        "degraded"
        if (completeness is not None and completeness < DEGRADED_COMPLETENESS_THRESHOLD)
        else "ok"
    )

    return {
        "total_rows": len(records),
        "valid_rows": valid_count,
        "unique_valid_slots": len(valid_pairs),
        "expected_slots": expected_slots,
        "completeness": completeness,
        "input_quality": input_quality,
        "invalid_rows": invalid_rows,
    }


def evaluate_predictions_against_actuals(
    joined_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], Optional[float]]:
    """Aggregate MAE, RMSE, and bias=(predicted - actual) per (zone_id, horizon_bucket).

    Each item in `joined_rows` has: zone_id, predicted_demand, actual_demand,
    model_version, and optional model_source / horizon_slots.
    """
    grouped: dict[tuple[int, str], list[tuple[float, float, str, str]]] = defaultdict(list)
    all_abs_errors: list[float] = []

    for row in joined_rows:
        z_id = int(row["zone_id"])
        bucket = str(row.get("horizon_bucket") or horizon_bucket(row.get("horizon_slots")))
        pred = float(row["predicted_demand"])
        actual = float(row["actual_demand"])
        ver = str(row.get("model_version") or "unknown")
        src = str(row.get("model_source") or "trained")
        grouped[(z_id, bucket)].append((pred, actual, ver, src))
        all_abs_errors.append(abs(pred - actual))

    aggregates: list[dict[str, Any]] = []
    for (z_id, bucket), items in sorted(grouped.items()):
        preds = np.array([p for p, _, _, _ in items], dtype=np.float64)
        acts = np.array([a for _, a, _, _ in items], dtype=np.float64)
        diffs = preds - acts
        aggregates.append({
            "zone_id": z_id,
            "horizon_bucket": bucket,
            "sample_count": len(items),
            "mae": round(float(np.mean(np.abs(diffs))), 6),
            "rmse": round(float(np.sqrt(np.mean(diffs ** 2))), 6),
            "bias": round(float(np.mean(diffs)), 6),
            "model_version": items[-1][2],
            "model_source": items[-1][3],
        })

    overall_mae = round(float(np.mean(all_abs_errors)), 6) if all_abs_errors else None
    return aggregates, overall_mae


def update_drift_state(
    prev_status: dict[str, Any],
    eval_date: date,
    daily_mae: float | None,
    validation_mae: float | None,
    multiplier: float = DRIFT_MAE_MULTIPLIER,
    consecutive_required: int = DRIFT_CONSECUTIVE_DAYS,
) -> dict[str, Any]:
    """Set drift flag if daily MAE exceeds 1.5x validation MAE for 3 consecutive days."""
    if daily_mae is None or validation_mae is None or validation_mae <= 0.0:
        return {
            "drift_detected": bool(prev_status.get("drift_detected", False)),
            "consecutive_drift_days": int(prev_status.get("consecutive_drift_days", 0)),
            "last_eval_date": eval_date.isoformat(),
            "last_daily_mae": daily_mae,
            "validation_mae": validation_mae,
        }

    threshold = multiplier * validation_mae
    prev_streak = int(prev_status.get("consecutive_drift_days", 0))
    if daily_mae > threshold:
        streak = prev_streak + 1
    else:
        streak = 0

    return {
        "drift_detected": streak >= consecutive_required,
        "consecutive_drift_days": streak,
        "threshold_mae": round(threshold, 6),
        "last_eval_date": eval_date.isoformat(),
        "last_daily_mae": round(daily_mae, 6),
        "validation_mae": round(validation_mae, 6),
    }


def compute_baseline_fallback_day(
    target_date: date,
    zone_inputs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Plain baseline fallback (same slot last week -> yesterday -> 0.35)."""
    issued_at = datetime.now(IST).isoformat()
    union_fallbacks: set[str] = {"ml_service_unreachable"}
    results = []

    for z_in in zone_inputs:
        d_vals = (list(z_in.get("day_d_values") or []) + [None] * SLOTS_PER_DAY)[:SLOTS_PER_DAY]
        d6_vals = (list(z_in.get("day_d_minus_6_values") or []) + [None] * SLOTS_PER_DAY)[:SLOTS_PER_DAY]
        zone_fb: set[str] = set()
        points = []
        for slot in range(SLOTS_PER_DAY):
            l7 = d6_vals[slot]
            l24 = d_vals[slot]
            slot_fb: list[str] = []
            if l7 is not None:
                pred = float(np.clip(float(l7), MIN_DEMAND, MAX_DEMAND))
            elif l24 is not None:
                pred = float(np.clip(float(l24), MIN_DEMAND, MAX_DEMAND))
                slot_fb.append("lag_7d")
                zone_fb.add("lag_7d")
            else:
                pred = BASELINE_DEFAULT_DEMAND
                slot_fb.extend(["lag_7d", "lag_24h"])
                zone_fb.update(["lag_7d", "lag_24h"])
            pred = round(pred, 4)
            p10 = round(max(MIN_DEMAND, pred - BASELINE_INTERVAL_HALF), 4)
            p90 = round(min(MAX_DEMAND, pred + BASELINE_INTERVAL_HALF), 4)
            points.append({
                "slot": slot,
                "predicted": pred,
                "p10": p10,
                "p90": p90,
                "model_confidence": BASELINE_CONFIDENCE,
                "fallback_features_used": slot_fb,
            })
        union_fallbacks.update(zone_fb)
        results.append({
            "zone_id": int(z_in["zone_id"]),
            "geohash": z_in["geohash"],
            "points": points,
            "fallback_features_used": sorted(zone_fb),
        })

    return {
        "target_date": target_date.isoformat(),
        "model_version": "fallback_baseline-v3",
        "model_source": "fallback_baseline",
        "issued_at": issued_at,
        "fallback_features_used": sorted(union_fallbacks),
        "results": results,
    }


def call_ml_forecast_day(
    ml_service_url: str,
    internal_key: str,
    target_date: date,
    zone_inputs: list[dict[str, Any]],
    timeout_s: int = 15,
) -> dict[str, Any]:
    url = f"{ml_service_url.rstrip('/')}/forecast/day"
    payload = json.dumps({
        "target_date": target_date.isoformat(),
        "zones": [
            {
                "zone_id": int(z["zone_id"]),
                "geohash": z["geohash"],
                "day_d_values": z["day_d_values"],
                "day_d_minus_6_values": z["day_d_minus_6_values"],
            }
            for z in zone_inputs
        ],
    }).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if internal_key:
        headers["X-Internal-Key"] = internal_key
    req = urllib.request.Request(url, data=payload, method="POST", headers=headers)
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _ist_day_bounds_utc(day_d: date) -> tuple[datetime, datetime]:
    start_ist = datetime(day_d.year, day_d.month, day_d.day, 0, 0, 0, tzinfo=IST)
    end_ist = start_ist + timedelta(days=1)
    return start_ist.astimezone(timezone.utc), end_ist.astimezone(timezone.utc)


def _extract_zone_day_slots(conn, zone_ids: list[int], target_day: date) -> dict[int, list[float | None]]:
    """Return 96-slot normalized demand arrays per zone_id strictly within target_day IST."""
    start_utc, end_utc = _ist_day_bounds_utc(target_day)
    arrays: dict[int, list[float | None]] = {zid: [None] * SLOTS_PER_DAY for zid in zone_ids}
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT r.zone_id, r.recorded_at, r.vehicle_count, z.capacity
            FROM traffic_sensor_records r
            JOIN zones z ON r.zone_id = z.id
            WHERE r.recorded_at >= %s AND r.recorded_at < %s
            ORDER BY r.recorded_at ASC
            """,
            (start_utc, end_utc),
        )
        for zid, rec_at, vc, cap in cur.fetchall():
            if rec_at.tzinfo is None:
                rec_at = rec_at.replace(tzinfo=timezone.utc)
            dt_ist = rec_at.astimezone(IST)
            if dt_ist.date() != target_day:
                continue
            slot = dt_ist.hour * 4 + (dt_ist.minute // 15)
            if 0 <= slot < SLOTS_PER_DAY and int(zid) in arrays:
                arrays[int(zid)][slot] = round(min(1.0, max(0.0, float(vc) / max(1, int(cap)))), 6)
    return arrays


def run_daily_job(
    *,
    target_date: date | None = None,
    weekly_dir: Path | None = None,
    zones_csv: Path | None = None,
    storage: ModelRegistryStorage | None = None,
    database_url: str | None = None,
    ml_service_url: str | None = None,
    internal_key: str | None = None,
    force_fallback: bool = False,
) -> dict[str, Any]:
    import psycopg2

    ml_root = Path(__file__).resolve().parents[1]
    try:
        from dotenv import load_dotenv

        load_dotenv(ml_root.parent / ".env", override=False)
    except ImportError:
        pass

    data_dir = Path(os.environ.get("DATA_DIR", str(ml_root.parent / "data")))
    weekly_dir = weekly_dir or (data_dir / "weekly")
    zones_csv = zones_csv or (data_dir / "zones.csv")
    storage = storage or build_storage_from_env()

    if target_date is None:
        target_date = (datetime.now(IST) - timedelta(days=1)).date()

    next_target_date = target_date + timedelta(days=1)
    iso_year, iso_wk, _ = target_date.isocalendar()
    week_label = f"{iso_year}-W{iso_wk:02d}"

    day_start_utc, day_end_utc = _ist_day_bounds_utc(target_date)
    db_url = database_url or resolve_database_url()
    is_local = "localhost" in db_url or "127.0.0.1" in db_url
    conn = psycopg2.connect(db_url, sslmode="disable" if is_local else "require")

    ml_url = (
        ml_service_url
        if ml_service_url is not None
        else os.environ.get("ML_SERVICE_URL", "http://127.0.0.1:8001").strip()
    )
    ml_key = (
        internal_key
        if internal_key is not None
        else os.environ.get("ML_INTERNAL_KEY", "").strip()
    )

    warnings: list[str] = []
    official_rows_inserted = 0
    official_total_for_tomorrow = 0
    forecast_model_source = "existing"
    forecast_model_version = "existing"
    fallback_features_used: list[str] = []
    stale_input = False

    try:
        with conn.cursor() as cur:
            cur.execute("SELECT id, geohash, capacity FROM zones ORDER BY id ASC")
            zone_rows = [{"zone_id": int(r[0]), "geohash": str(r[1]), "capacity": int(r[2])} for r in cur.fetchall()]
            if not zone_rows:
                raise RuntimeError("No zones seeded in PostgreSQL `zones` table.")
            zone_ids = [z["zone_id"] for z in zone_rows]

            # 1. Validate day D's sensor readings
            cur.execute(
                """
                SELECT r.recorded_at, z.geohash, z.capacity, r.vehicle_count
                FROM traffic_sensor_records r
                JOIN zones z ON r.zone_id = z.id
                WHERE r.recorded_at >= %s AND r.recorded_at < %s
                """,
                (day_start_utc, day_end_utc),
            )
            raw_readings = [
                {"recorded_at": r[0], "geohash": r[1], "capacity": r[2], "vehicle_count": r[3]}
                for r in cur.fetchall()
            ]
            validation_summary = validate_daily_readings(raw_readings, expected_zones=len(zone_rows))
            input_quality = validation_summary["input_quality"]
            stale_input = validation_summary["valid_rows"] == 0
            if stale_input:
                warnings.append(f"Missing sensor readings for day D ({target_date.isoformat()}); marking stale_input=true.")
            elif input_quality == "degraded":
                warnings.append(
                    f"Day D ({target_date.isoformat()}) completeness={validation_summary['completeness']:.1%} < 95%; input_quality='degraded'."
                )

            # 2. Evaluate the official forecast previously issued for day D
            cur.execute(
                """
                WITH slot_actuals AS (
                    SELECT r.zone_id,
                           ((EXTRACT(HOUR FROM (r.recorded_at AT TIME ZONE 'Asia/Kolkata'))::int * 4)
                            + (EXTRACT(MINUTE FROM (r.recorded_at AT TIME ZONE 'Asia/Kolkata'))::int / 15)) AS slot,
                           AVG(r.vehicle_count) AS avg_vehicle_count
                    FROM traffic_sensor_records r
                    WHERE r.recorded_at >= %s AND r.recorded_at < %s
                    GROUP BY r.zone_id, slot
                )
                SELECT
                    df.zone_id,
                    df.slot,
                    df.predicted,
                    (sa.avg_vehicle_count::float / GREATEST(1, z.capacity)) AS actual_demand,
                    df.model_version,
                    df.model_source
                FROM daily_forecasts df
                JOIN zones z ON df.zone_id = z.id
                JOIN slot_actuals sa
                  ON sa.zone_id = df.zone_id
                 AND sa.slot = df.slot
                WHERE df.target_date = %s
                  AND df.is_official = TRUE
                """,
                (day_start_utc, day_end_utc, target_date),
            )
            joined_rows = [
                {
                    "zone_id": row[0],
                    "slot": row[1],
                    "horizon_bucket": "D+1",
                    "predicted_demand": float(row[2]),
                    "actual_demand": float(row[3]),
                    "model_version": row[4],
                    "model_source": row[5],
                }
                for row in cur.fetchall()
            ]

            aggregates, daily_mae = evaluate_predictions_against_actuals(joined_rows)

            for agg in aggregates:
                cur.execute(
                    """
                    INSERT INTO forecast_evaluation
                      (eval_date, zone_id, horizon_bucket, sample_count, mae, rmse, bias, model_version, model_source)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (eval_date, zone_id, horizon_bucket) DO UPDATE SET
                      sample_count = EXCLUDED.sample_count,
                      mae = EXCLUDED.mae,
                      rmse = EXCLUDED.rmse,
                      bias = EXCLUDED.bias,
                      model_version = EXCLUDED.model_version,
                      model_source = EXCLUDED.model_source
                    """,
                    (
                        target_date,
                        agg["zone_id"],
                        agg["horizon_bucket"],
                        agg["sample_count"],
                        agg["mae"],
                        agg["rmse"],
                        agg["bias"],
                        agg["model_version"],
                        agg["model_source"],
                    ),
                )

            # 3. Forecast D+1 cleanly and idempotently (official forecast is never overwritten)
            cur.execute(
                """
                SELECT COUNT(*), MAX(model_version), MAX(model_source)
                FROM daily_forecasts
                WHERE target_date = %s AND is_official = TRUE
                """,
                (next_target_date,),
            )
            existing_count, existing_ver, existing_src = cur.fetchone()
            existing_count = int(existing_count or 0)

            day_d_map = _extract_zone_day_slots(conn, zone_ids, target_date)
            day_d6_map = _extract_zone_day_slots(conn, zone_ids, target_date - timedelta(days=6))

            zone_inputs = [
                {
                    "zone_id": z["zone_id"],
                    "geohash": z["geohash"],
                    "day_d_values": day_d_map[z["zone_id"]],
                    "day_d_minus_6_values": day_d6_map[z["zone_id"]],
                }
                for z in zone_rows
            ]

            if existing_count >= len(zone_rows) * SLOTS_PER_DAY:
                official_total_for_tomorrow = existing_count
                forecast_model_version = str(existing_ver or "existing")
                forecast_model_source = str(existing_src or "trained")
            else:
                if force_fallback or not ml_url:
                    ml_resp = compute_baseline_fallback_day(next_target_date, zone_inputs)
                    warnings.append(
                        f"ML service disabled/unconfigured for {next_target_date.isoformat()}; stored fallback_baseline."
                    )
                else:
                    try:
                        ml_resp = call_ml_forecast_day(ml_url, ml_key, next_target_date, zone_inputs)
                    except Exception as err:
                        warn_msg = (
                            f"ML service unreachable ({err}); stored {next_target_date.isoformat()} "
                            f"forecast with model_source='fallback_baseline'."
                        )
                        print(f"[daily] WARNING: {warn_msg}")
                        warnings.append(warn_msg)
                        ml_resp = compute_baseline_fallback_day(next_target_date, zone_inputs)

                forecast_model_version = str(ml_resp.get("model_version") or "unknown")
                forecast_model_source = str(ml_resp.get("model_source") or "trained")
                issued_at_str = ml_resp.get("issued_at") or datetime.now(IST).isoformat()
                fb_union = set(ml_resp.get("fallback_features_used") or [])
                if stale_input:
                    fb_union.update(["day_d_mean", "day_d_peak", "day_d_last_hour_mean", "lag_24h"])
                fallback_features_used = sorted(fb_union)

                forecast_rows_to_insert = []
                for z_res in ml_resp["results"]:
                    zid = int(z_res["zone_id"])
                    gh = str(z_res["geohash"])
                    z_fb = sorted(set(z_res.get("fallback_features_used") or []) | fb_union)
                    for pt in z_res["points"]:
                        forecast_rows_to_insert.append((
                            next_target_date,
                            issued_at_str,
                            forecast_model_version,
                            forecast_model_source,
                            zid,
                            gh,
                            int(pt["slot"]),
                            float(pt["predicted"]),
                            float(pt["p10"]),
                            float(pt["p90"]),
                            float(pt.get("model_confidence", 0.5)),
                            stale_input,
                            input_quality,
                            z_fb,
                        ))

                if hasattr(cur, "connection"):
                    from psycopg2.extras import execute_values

                    chunk_rows = [
                        (r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[10], True, r[11], r[12], r[13])
                        for r in forecast_rows_to_insert
                    ]
                    inserted_res = execute_values(
                        cur,
                        """
                        INSERT INTO daily_forecasts (
                            target_date, issued_at, model_version, model_source,
                            zone_id, geohash, slot, predicted, p10, p90,
                            model_confidence, is_official, stale_input, input_quality,
                            fallback_features_used
                        )
                        VALUES %s
                        ON CONFLICT (target_date, geohash, slot) WHERE is_official = TRUE DO NOTHING
                        RETURNING id
                        """,
                        chunk_rows,
                        page_size=500,
                        fetch=True,
                    )
                    official_rows_inserted += len(inserted_res)
                else:
                    for row_params in forecast_rows_to_insert:
                        cur.execute(
                            """
                            INSERT INTO daily_forecasts (
                                target_date, issued_at, model_version, model_source,
                                zone_id, geohash, slot, predicted, p10, p90,
                                model_confidence, is_official, stale_input, input_quality,
                                fallback_features_used
                            )
                            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, TRUE, %s, %s, %s)
                            ON CONFLICT (target_date, geohash, slot) WHERE is_official = TRUE DO NOTHING
                            """,
                            row_params,
                        )
                        official_rows_inserted += cur.rowcount

                cur.execute(
                    "SELECT COUNT(*) FROM daily_forecasts WHERE target_date = %s AND is_official = TRUE",
                    (next_target_date,),
                )
                official_total_for_tomorrow = int(cur.fetchone()[0] or 0)

            conn.commit()
    finally:
        conn.close()

    # 4. Export/refresh week CSV in data/weekly/ (skip empty export crash cleanly if zones.csv present)
    export_res = export_week(week_label, weekly_dir, zones_csv, database_url=db_url)

    # 5. Check drift vs current champion validation MAE
    val_mae = None
    try:
        loaded = storage.load_current()
        if loaded is not None:
            _, manifest, _ = loaded
            val_mae = manifest.get("metrics_summary", {}).get("blend", {}).get("mae")
    except Exception as err:
        warnings.append(f"Unable to read registry validation MAE for drift check: {err}")
        print(f"[daily] WARNING: Unable to load current model for drift check: {err}")
        val_mae = None

    prev_drift = storage.get_drift_status()
    new_drift = update_drift_state(prev_drift, target_date, daily_mae, val_mae)
    storage.set_drift_status(new_drift)
    storage.update_pipeline_status({
        "last_daily_run_at": datetime.now(IST).isoformat(),
        "last_daily_eval_date": target_date.isoformat(),
        "last_forecast_target_date": next_target_date.isoformat(),
    })

    return {
        "eval_date": target_date.isoformat(),
        "forecast_target_date": next_target_date.isoformat(),
        "week": week_label,
        "validation": validation_summary,
        "input_quality": input_quality,
        "stale_input": stale_input,
        "fallback_features_used": fallback_features_used,
        "exported_rows": export_res["exported_rows"],
        "evaluated_buckets": len(aggregates),
        "daily_mae": daily_mae,
        "official_rows_inserted": official_rows_inserted,
        "official_total_for_tomorrow": official_total_for_tomorrow,
        "forecast_model_version": forecast_model_version,
        "forecast_model_source": forecast_model_source,
        "drift_status": new_drift,
        "warnings": warnings,
    }


def _find_catch_up_dates(db_url: str, end_date: date, max_lookback_days: int = 31) -> list[date]:
    import psycopg2

    is_local = "localhost" in db_url or "127.0.0.1" in db_url
    conn = psycopg2.connect(db_url, sslmode="disable" if is_local else "require")
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT MAX(eval_date) FROM forecast_evaluation")
            max_eval = cur.fetchone()[0]
            cur.execute("SELECT MIN((recorded_at AT TIME ZONE 'Asia/Kolkata')::date) FROM traffic_sensor_records")
            min_rec = cur.fetchone()[0]
            cur.execute("SELECT MAX((recorded_at AT TIME ZONE 'Asia/Kolkata')::date) FROM traffic_sensor_records")
            max_rec = cur.fetchone()[0]

            if max_eval is not None:
                start_d = max_eval + timedelta(days=1)
            elif min_rec is not None:
                start_d = max(min_rec, end_date - timedelta(days=max_lookback_days))
            elif max_rec is not None:
                start_d = min(max_rec, end_date)
            else:
                start_d = end_date
    finally:
        conn.close()

    if start_d > end_date:
        return [end_date]
    days: list[date] = []
    cur_d = start_d
    while cur_d <= end_date:
        days.append(cur_d)
        cur_d += timedelta(days=1)
    return days


def main() -> None:
    try:
        from dotenv import load_dotenv

        ml_root = Path(__file__).resolve().parents[1]
        load_dotenv(ml_root.parent / ".env", override=False)
    except ImportError:
        pass

    parser = argparse.ArgumentParser(description="Gridlock day-ahead daily validation, evaluation & D+1 forecast job.")
    parser.add_argument("--date", default=None, help="IST date D YYYY-MM-DD (default: yesterday IST).")
    parser.add_argument("--catch-up", action="store_true", help="Backfill missed days chronologically up through --date.")
    parser.add_argument("--force-fallback", action="store_true", help="Force fallback_baseline without calling ML service.")
    args = parser.parse_args()

    t_date = date.fromisoformat(args.date) if args.date else (datetime.now(IST) - timedelta(days=1)).date()
    if args.catch_up:
        db_url = resolve_database_url()
        dates_to_run = _find_catch_up_dates(db_url, t_date)
    else:
        dates_to_run = [t_date]

    for d in dates_to_run:
        result = run_daily_job(target_date=d, force_fallback=args.force_fallback)
        print(
            f"[daily] {result['eval_date']} -> D+1={result['forecast_target_date']} | "
            f"ingested={result['validation']['valid_rows']} ({result['input_quality']}) | "
            f"yesterday_mae={result['daily_mae']} | "
            f"forecast_rows={result['official_total_for_tomorrow']} (inserted={result['official_rows_inserted']}, "
            f"src={result['forecast_model_source']}, ver={result['forecast_model_version']}) | "
            f"stale_input={result['stale_input']} | drift={result['drift_status']['drift_detected']}"
        )
        for w in result["warnings"]:
            print(f"[daily] WARNING: {w}")


if __name__ == "__main__":
    main()
