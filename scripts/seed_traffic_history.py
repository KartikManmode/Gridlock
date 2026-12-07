"""Seed PostgreSQL traffic_sensor_records from canonical closed weekly CSVs."""

import csv
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path


def get_database_url():
    if os.environ.get("DATABASE_URL"):
        return os.environ["DATABASE_URL"]

    candidates = [
        Path(__file__).resolve().parent.parent / "gridlock_app/.env",
        Path(__file__).resolve().parent.parent / ".env",
    ]
    for env_path in candidates:
        if env_path.exists():
            for line in env_path.read_text(encoding="utf-8").splitlines():
                if line.startswith("DATABASE_URL="):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
    return None


def resolve_weekly_files(max_weeks: int = 8) -> list[Path]:
    weekly_dir = Path(__file__).resolve().parent.parent / "gridlock_app/data/weekly"
    if not weekly_dir.exists():
        raise FileNotFoundError(f"Weekly data directory not found: {weekly_dir}")

    index_path = weekly_dir / "_index.json"
    if index_path.exists():
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        closed = [w for w in index_data.get("weeks", []) if w.get("status") == "closed"]
        if closed:
            return [weekly_dir / w["file"] for w in closed[-max_weeks:]]

    return sorted(weekly_dir.glob("*-W*.csv"))[-max_weeks:]


def run_seed():
    db_url = get_database_url()
    if not db_url:
        print("❌ DATABASE_URL not found.")
        sys.exit(1)

    try:
        import psycopg2
        from psycopg2.extras import execute_values
    except ImportError:
        print("psycopg2 not installed in this environment. Use `node src/scripts/seed_traffic_history.js`.")
        sys.exit(1)

    weekly_files = resolve_weekly_files(max_weeks=8)
    if not weekly_files:
        raise FileNotFoundError("No weekly CSV files found in gridlock_app/data/weekly.")

    is_local = "localhost" in db_url or "127.0.0.1" in db_url
    conn = psycopg2.connect(db_url, sslmode="disable" if is_local else "require")
    cur = conn.cursor()

    cur.execute("SELECT id, geohash FROM zones ORDER BY id ASC;")
    zone_by_geohash = {gh: zid for zid, gh in cur.fetchall()}

    total_upserted = 0
    latest_by_zone = {}

    print(f"Seeding {len(weekly_files)} weekly CSV(s) across {len(zone_by_geohash)} zones...")
    for csv_path in weekly_files:
        rows = []
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                zid = zone_by_geohash.get(row["geohash"].strip())
                if not zid:
                    continue
                demand = min(1.0, max(0.0, float(row["demand"])))
                vehicle_count = int(row["vehicle_count"])
                temperature = float(row.get("temperature") or 26.5)
                weather = (row.get("weather") or "Sunny").strip()
                speed = max(10, int(round(65.0 * (1.0 - demand * 0.75))))
                source = "sensor" if row.get("source") == "sensor" else "synthetic"
                dt_utc = datetime.fromisoformat(row["ts"].replace("Z", "+00:00")).astimezone(timezone.utc)
                rows.append((zid, dt_utc, vehicle_count, speed, weather, temperature, source))

                prev = latest_by_zone.get(zid)
                if prev is None or dt_utc > prev[0]:
                    latest_by_zone[zid] = (dt_utc, demand)

        execute_values(
            cur,
            """
            INSERT INTO traffic_sensor_records
              (zone_id, recorded_at, vehicle_count, average_speed, weather_condition, temperature, source)
            VALUES %s
            ON CONFLICT (zone_id, recorded_at) DO UPDATE SET
              vehicle_count = EXCLUDED.vehicle_count,
              average_speed = EXCLUDED.average_speed,
              weather_condition = EXCLUDED.weather_condition,
              temperature = EXCLUDED.temperature,
              source = EXCLUDED.source;
            """,
            rows,
            page_size=1000,
        )
        total_upserted += len(rows)
        print(f"✓ Loaded {csv_path.name} ({len(rows)} rows)")

    for zid, (_, occ) in latest_by_zone.items():
        level = "SEVERE" if occ >= 0.90 else "HIGH" if occ >= 0.65 else "MEDIUM" if occ >= 0.35 else "LOW"
        cur.execute("UPDATE zones SET current_congestion_level = %s WHERE id = %s;", (level, zid))

    conn.commit()
    cur.close()
    conn.close()
    print(f"✓ Backfilled {total_upserted} on-grid records successfully into PostgreSQL.")


if __name__ == "__main__":
    run_seed()
