"""Export an ISO week of sensor readings from PostgreSQL into canonical weekly CSV.

Usage (from gridlock_app/ml_service):
    python -m jobs.export_week --week 2026-W49
"""

from __future__ import annotations

import argparse
import csv
import os
from datetime import datetime, timezone
from pathlib import Path

from jobs.weekly_index import (
    CANONICAL_FIELDS,
    IST,
    parse_iso_week_bounds,
    refresh_weekly_index,
)


def resolve_database_url() -> str:
    if os.environ.get("DATABASE_URL"):
        return os.environ["DATABASE_URL"]
    parents = Path(__file__).resolve().parents
    candidates = []
    if len(parents) > 3:
        candidates.extend([parents[3] / "gridlock_app/.env", parents[3] / ".env"])
    if len(parents) > 2:
        candidates.append(parents[2] / ".env")
    candidates.append(parents[1] / ".env")
    for env_path in candidates:
        if env_path.exists():
            for line in env_path.read_text(encoding="utf-8").splitlines():
                if line.startswith("DATABASE_URL="):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError("DATABASE_URL environment variable is not set.")


def rows_to_canonical_csv(records: list[dict], out_path: Path) -> int:
    """Write sorted canonical weekly rows atomically (idempotent, no silent fill)."""
    deduped: dict[tuple[str, str], dict] = {}
    for rec in records:
        recorded_at = rec["recorded_at"]
        if isinstance(recorded_at, str):
            dt = datetime.fromisoformat(recorded_at.replace("Z", "+00:00"))
        else:
            dt = recorded_at
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        dt_ist = dt.astimezone(IST)
        ts_iso = dt_ist.isoformat()

        geohash = str(rec["geohash"]).strip()
        capacity = max(1, int(rec["capacity"]))
        vehicle_count = int(rec["vehicle_count"])
        demand = min(1.0, max(0.0, vehicle_count / capacity))
        temperature = float(rec.get("temperature") if rec.get("temperature") is not None else 26.5)
        weather = str(rec.get("weather_condition") or "Sunny").strip()
        source = "synthetic" if rec.get("source") == "synthetic" else "sensor"

        deduped[(ts_iso, geohash)] = {
            "ts": ts_iso,
            "geohash": geohash,
            "demand": f"{demand:.6f}",
            "vehicle_count": vehicle_count,
            "temperature": f"{temperature:.2f}",
            "weather": weather,
            "source": source,
        }

    sorted_rows = [deduped[k] for k in sorted(deduped.keys())]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".csv.tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CANONICAL_FIELDS)
        writer.writeheader()
        writer.writerows(sorted_rows)
    tmp_path.replace(out_path)
    return len(sorted_rows)


def export_week(
    week_label: str,
    weekly_dir: Path,
    zones_csv: Path,
    database_url: str | None = None,
) -> dict:
    """Query PostgreSQL for the given ISO week and export canonical CSV + index."""
    import psycopg2

    start_ist, end_ist = parse_iso_week_bounds(week_label)
    start_utc = start_ist.astimezone(timezone.utc)
    end_utc = end_ist.astimezone(timezone.utc)

    db_url = database_url or resolve_database_url()
    is_local = "localhost" in db_url or "127.0.0.1" in db_url
    conn = psycopg2.connect(db_url, sslmode="disable" if is_local else "require")
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT column_name
                FROM information_schema.columns
                WHERE table_name = 'traffic_sensor_records'
                """
            )
            cols = {r[0] for r in cur.fetchall()}
            temp_expr = "r.temperature" if "temperature" in cols else "26.5::numeric AS temperature"
            source_expr = "r.source" if "source" in cols else "'sensor'::varchar AS source"

            cur.execute(
                f"""
                SELECT
                    r.recorded_at,
                    z.geohash,
                    z.capacity,
                    r.vehicle_count,
                    r.weather_condition,
                    {temp_expr},
                    {source_expr}
                FROM traffic_sensor_records r
                JOIN zones z ON r.zone_id = z.id
                WHERE r.recorded_at >= %s AND r.recorded_at <= %s
                ORDER BY r.recorded_at ASC, z.geohash ASC
                """,
                (start_utc, end_utc),
            )
            fetched = cur.fetchall()
            if not zones_csv.exists():
                bundled_zones = Path(__file__).resolve().parents[1] / "app" / "zones.csv"
                zones_csv.parent.mkdir(parents=True, exist_ok=True)
                if bundled_zones.exists():
                    zones_csv.write_bytes(bundled_zones.read_bytes())
                else:
                    cur.execute(
                        """
                        SELECT id, geohash, junction_name, latitude, longitude, capacity, zone_tier
                        FROM zones ORDER BY id ASC
                        """
                    )
                    zrows = cur.fetchall()
                    with zones_csv.open("w", encoding="utf-8", newline="") as zf:
                        zw = csv.writer(zf)
                        zw.writerow(["zone_id", "geohash", "junction_name", "latitude", "longitude", "capacity", "zone_tier", "road_type", "lanes", "large_vehicles"])
                        for zid, gh, jname, lat, lon, cap, tier in zrows:
                            zw.writerow([zid, gh, jname, lat, lon, cap, tier or "Core City", "Arterial", 4, "Allowed"])
    finally:
        conn.close()

    records = [
        {
            "recorded_at": row[0],
            "geohash": row[1],
            "capacity": row[2],
            "vehicle_count": row[3],
            "weather_condition": row[4],
            "temperature": row[5],
            "source": row[6],
        }
        for row in fetched
    ]

    out_path = weekly_dir / f"{week_label}.csv"
    exported_count = rows_to_canonical_csv(records, out_path)
    index_payload = refresh_weekly_index(weekly_dir, zones_csv)
    week_entry = next((w for w in index_payload["weeks"] if w["week"] == week_label), None)
    return {
        "week": week_label,
        "exported_rows": exported_count,
        "file": str(out_path),
        "index_entry": week_entry,
    }


def main() -> None:
    ml_root = Path(__file__).resolve().parents[1]
    try:
        from dotenv import load_dotenv

        load_dotenv(ml_root.parent / ".env", override=False)
    except ImportError:
        pass

    app_data_dir = Path(os.environ.get("DATA_DIR", str(ml_root.parent / "data")))
    parser = argparse.ArgumentParser(description="Export a week of sensor readings from Postgres to CSV.")
    parser.add_argument("--week", required=True, help="ISO week label, e.g. 2026-W49")
    parser.add_argument("--weekly-dir", type=Path, default=app_data_dir / "weekly")
    parser.add_argument("--zones-csv", type=Path, default=app_data_dir / "zones.csv")
    args = parser.parse_args()

    result = export_week(args.week, args.weekly_dir, args.zones_csv)
    print(
        f"Exported {result['exported_rows']} rows for {result['week']} -> {result['file']} "
        f"(status={result['index_entry']['status']}, missing={result['index_entry']['missing_slots']})"
    )


if __name__ == "__main__":
    main()
