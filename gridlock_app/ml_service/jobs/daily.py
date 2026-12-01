"""Daily scheduled job (00:15 IST): validate yesterday's readings, update open week,
evaluate yesterday's predictions against actuals, and track drift.

Does NOT retrain models.

Usage (from gridlock_app/ml_service):
    python -m jobs.daily [--date YYYY-MM-DD]
"""

from __future__ import annotations

import argparse
import os
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np

from app.blend import horizon_bucket
from app.features import IST
from jobs.export_week import export_week, resolve_database_url
from registry.storage import ModelRegistryStorage, build_storage_from_env

DRIFT_MAE_MULTIPLIER = 1.5
DRIFT_CONSECUTIVE_DAYS = 3


def validate_daily_readings(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Validate yesterday's sensor readings for out-of-range demand or off-grid timestamps."""
    invalid_rows = []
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

    return {
        "total_rows": len(records),
        "valid_rows": valid_count,
        "invalid_rows": invalid_rows,
    }


def evaluate_predictions_against_actuals(
    joined_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], Optional[float]]:
    """Aggregate MAE and bias=(predicted - actual) per (zone_id, horizon_bucket).

    Each item in `joined_rows` has: zone_id, horizon_slots, predicted_demand,
    actual_demand, model_version.
    """
    grouped: dict[tuple[int, str], list[tuple[float, float, str]]] = defaultdict(list)
    all_abs_errors: list[float] = []

    for row in joined_rows:
        z_id = int(row["zone_id"])
        bucket = horizon_bucket(int(row.get("horizon_slots") or 1))
        pred = float(row["predicted_demand"])
        actual = float(row["actual_demand"])
        ver = str(row.get("model_version") or "unknown")
        grouped[(z_id, bucket)].append((pred, actual, ver))
        all_abs_errors.append(abs(pred - actual))

    aggregates: list[dict[str, Any]] = []
    for (z_id, bucket), items in sorted(grouped.items()):
        preds = np.array([p for p, _, _ in items], dtype=np.float64)
        acts = np.array([a for _, a, _ in items], dtype=np.float64)
        diffs = preds - acts
        aggregates.append({
            "zone_id": z_id,
            "horizon_bucket": bucket,
            "sample_count": len(items),
            "mae": round(float(np.mean(np.abs(diffs))), 6),
            "bias": round(float(np.mean(diffs)), 6),
            "model_version": items[-1][2],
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


def run_daily_job(
    *,
    target_date: date | None = None,
    weekly_dir: Path | None = None,
    zones_csv: Path | None = None,
    storage: ModelRegistryStorage | None = None,
    database_url: str | None = None,
) -> dict[str, Any]:
    import psycopg2

    ml_root = Path(__file__).resolve().parents[1]
    data_dir = Path(os.environ.get("DATA_DIR", str(ml_root.parent / "data")))
    weekly_dir = weekly_dir or (data_dir / "weekly")
    zones_csv = zones_csv or (data_dir / "zones.csv")
    storage = storage or build_storage_from_env()

    if target_date is None:
        target_date = (datetime.now(IST) - timedelta(days=1)).date()

    iso_year, iso_wk, _ = target_date.isocalendar()
    week_label = f"{iso_year}-W{iso_wk:02d}"

    day_start_ist = datetime(target_date.year, target_date.month, target_date.day, 0, 0, 0, tzinfo=IST)
    day_end_ist = day_start_ist + timedelta(days=1)
    day_start_utc = day_start_ist.astimezone(timezone.utc)
    day_end_utc = day_end_ist.astimezone(timezone.utc)

    db_url = database_url or resolve_database_url()
    is_local = "localhost" in db_url or "127.0.0.1" in db_url
    conn = psycopg2.connect(db_url, sslmode="disable" if is_local else "require")

    try:
        with conn.cursor() as cur:
            # 1. Validate yesterday's sensor readings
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
            validation_summary = validate_daily_readings(raw_readings)

            # 2. Join yesterday's logged trained predictions to actuals
            cur.execute(
                """
                SELECT
                    p.zone_id,
                    COALESCE(p.horizon_slots, 1) AS horizon_slots,
                    p.predicted_volume,
                    (r.vehicle_count::float / GREATEST(1, z.capacity)) AS actual_demand,
                    COALESCE(p.model_version, 'unknown') AS model_version
                FROM prediction_logs p
                JOIN zones z ON p.zone_id = z.id
                JOIN LATERAL (
                    SELECT sr.vehicle_count
                    FROM traffic_sensor_records sr
                    WHERE sr.zone_id = p.zone_id
                      AND sr.recorded_at >= p.target_timestamp - INTERVAL '7 minutes'
                      AND sr.recorded_at <= p.target_timestamp + INTERVAL '7 minutes'
                    ORDER BY ABS(EXTRACT(EPOCH FROM (sr.recorded_at - p.target_timestamp))) ASC
                    LIMIT 1
                ) r ON TRUE
                WHERE p.target_timestamp >= %s
                  AND p.target_timestamp < %s
                  AND COALESCE(p.model_source, 'trained') = 'trained'
                """,
                (day_start_utc, day_end_utc),
            )
            joined_rows = [
                {
                    "zone_id": row[0],
                    "horizon_slots": row[1],
                    "predicted_demand": float(row[2]),
                    "actual_demand": float(row[3]),
                    "model_version": row[4],
                }
                for row in cur.fetchall()
            ]

            aggregates, daily_mae = evaluate_predictions_against_actuals(joined_rows)

            for agg in aggregates:
                cur.execute(
                    """
                    INSERT INTO forecast_evaluation
                      (eval_date, zone_id, horizon_bucket, sample_count, mae, bias, model_version)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (eval_date, zone_id, horizon_bucket) DO UPDATE SET
                      sample_count = EXCLUDED.sample_count,
                      mae = EXCLUDED.mae,
                      bias = EXCLUDED.bias,
                      model_version = EXCLUDED.model_version
                    """,
                    (
                        target_date,
                        agg["zone_id"],
                        agg["horizon_bucket"],
                        agg["sample_count"],
                        agg["mae"],
                        agg["bias"],
                        agg["model_version"],
                    ),
                )
            conn.commit()
    finally:
        conn.close()

    # 3. Export/refresh the week file in data/weekly/
    export_res = export_week(week_label, weekly_dir, zones_csv, database_url=db_url)

    # 4. Check drift vs current champion validation MAE
    val_mae = None
    try:
        loaded = storage.load_current()
        if loaded is not None:
            _, manifest, _ = loaded
            val_mae = manifest.get("metrics_summary", {}).get("blend", {}).get("mae")
    except Exception:
        val_mae = None

    prev_drift = storage.get_drift_status()
    new_drift = update_drift_state(prev_drift, target_date, daily_mae, val_mae)
    storage.set_drift_status(new_drift)

    return {
        "eval_date": target_date.isoformat(),
        "week": week_label,
        "validation": validation_summary,
        "exported_rows": export_res["exported_rows"],
        "evaluated_buckets": len(aggregates),
        "daily_mae": daily_mae,
        "drift_status": new_drift,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Gridlock daily sensor validation & evaluation job.")
    parser.add_argument("--date", default=None, help="IST date YYYY-MM-DD (default: yesterday IST).")
    args = parser.parse_args()
    t_date = date.fromisoformat(args.date) if args.date else None
    result = run_daily_job(target_date=t_date)
    print(f"[daily] {result['eval_date']} | valid={result['validation']['valid_rows']} | "
          f"buckets={result['evaluated_buckets']} | daily_mae={result['daily_mae']} | "
          f"drift={result['drift_status']['drift_detected']}")


if __name__ == "__main__":
    main()
