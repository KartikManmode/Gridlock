import os
import sys
import csv
import math
from datetime import datetime, timedelta

def get_database_url():
    if os.environ.get("DATABASE_URL"):
        return os.environ["DATABASE_URL"]

    candidates = [
        os.path.abspath(os.path.join(os.path.dirname(__file__), "../gridlock_app/.env")),
        os.path.abspath(os.path.join(os.path.dirname(__file__), "../.env")),
    ]
    for env_path in candidates:
        if os.path.exists(env_path):
            with open(env_path, "r") as f:
                for line in f:
                    if line.startswith("DATABASE_URL="):
                        return line.split("=", 1)[1].strip().strip('"').strip("'")
    return None

def load_bangalore_dataset():
    dataset_candidates = [
        os.path.abspath(os.path.join(os.path.dirname(__file__), "../gridlock_app/data/dataset/bangalore_traffic_dataset.csv")),
        os.path.abspath(os.path.join(os.path.dirname(__file__), "../data/dataset/bangalore_traffic_dataset.csv")),
    ]
    dataset_path = None
    for p in dataset_candidates:
        if os.path.exists(p):
            dataset_path = p
            break

    if not dataset_path:
        raise FileNotFoundError("Bangalore traffic dataset not found.")

    data_map = {}
    with open(dataset_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            geohash = row["geohash"].strip()
            ts = row["timestamp"].strip()
            demand = float(row["demand"])
            temp = float(row.get("Temperature", 26.5))
            weather = row.get("Weather", "Sunny").upper()

            if geohash not in data_map:
                data_map[geohash] = {}
            data_map[geohash][ts] = {"demand": demand, "temp": temp, "weather": weather}

    return data_map

def run_seed():
    db_url = get_database_url()
    if not db_url:
        print("❌ DATABASE_URL not found.")
        sys.exit(1)

    try:
        import psycopg2
    except ImportError:
        print("psycopg2 not installed in this environment. Running Node runner `node src/scripts/seed_traffic_history.js`.")
        sys.exit(1)

    dataset_map = load_bangalore_dataset()
    conn = psycopg2.connect(db_url, sslmode="require")
    cur = conn.cursor()

    cur.execute("SELECT id, geohash, junction_name, capacity FROM zones ORDER BY id ASC;")
    zones = cur.fetchall()

    now = datetime.utcnow()
    total_sensors = 0

    print(f"Seeding 96 time-slots of real Bangalore traffic for {len(zones)} zones...")
    for zone_id, geohash, name, capacity in zones:
        cap = capacity or 2000
        zone_readings = dataset_map.get(geohash, {})

        for i in range(95, -1, -1):
            slot_time = now - timedelta(minutes=i * 15)
            h = slot_time.hour
            m = (slot_time.minute // 15) * 15
            slot_key = f"{h}:{m}"

            reading = zone_readings.get(slot_key, {"demand": 0.35, "temp": 26.5, "weather": "CLEAR"})
            demand = reading["demand"]
            vehicle_count = max(15, int(round(demand * cap)))
            speed = max(10, int(round(65.0 * (1.0 - demand * 0.75))))
            weather = reading["weather"]

            cur.execute("""
                INSERT INTO traffic_sensor_records (zone_id, vehicle_count, average_speed, weather_condition, recorded_at)
                VALUES (%s, %s, %s, %s, %s);
            """, (zone_id, vehicle_count, speed, weather, slot_time))

            # Predicted volume and congestion index
            pred_vol = int(round(demand * cap * 1.02))
            cong_index = round(demand * 100, 2)
            cur.execute("""
                INSERT INTO prediction_logs (zone_id, requested_by, target_timestamp, predicted_volume, congestion_index, model_confidence)
                VALUES (%s, %s, %s, %s, %s, %s);
            """, (zone_id, None, slot_time, pred_vol, cong_index, 0.94))

            total_sensors += 1

        # Update zone congestion level based on latest
        occ = demand
        level = "SEVERE" if occ >= 0.90 else "HIGH" if occ >= 0.65 else "MEDIUM" if occ >= 0.35 else "LOW"
        cur.execute("UPDATE zones SET current_congestion_level = %s WHERE id = %s;", (level, zone_id))

    conn.commit()
    cur.close()
    conn.close()
    print(f"✓ Backfilled {total_sensors} records successfully into PostgreSQL.")

if __name__ == "__main__":
    run_seed()
