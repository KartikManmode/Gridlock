import os
import sys
from urllib.parse import urlparse

BANGALORE_ZONES = [
    (1, 'qp02zt', 'Silk Board Chokepoint', 12.9177, 77.6238, 3500, 'SEVERE', 'Core City'),
    (2, 'qp02z1', 'MG Road Junction', 12.9756, 77.6066, 2200, 'HIGH', 'Core City'),
    (3, 'qp08bj', 'Indiranagar 100ft Rd', 12.9784, 77.6408, 1800, 'MEDIUM', 'Mid-Ring'),
    (4, 'qp08gt', 'Hebbal Flyover', 13.0358, 77.5970, 3200, 'HIGH', 'Mid-Ring'),
    (5, 'qp02zm', 'Koramangala Sony World', 12.9345, 77.6266, 2000, 'SEVERE', 'Core City'),
    (6, 'qp08fz', 'Whitefield ITPL Hub', 12.9855, 77.7366, 2800, 'HIGH', 'Periphery'),
    (7, 'qp02zp', 'BTM Layout 2nd Stage', 12.9166, 77.6101, 1600, 'MEDIUM', 'Core City'),
    (8, 'qp08by', 'Marathahalli Bridge', 12.9592, 77.6974, 2500, 'SEVERE', 'Mid-Ring'),
    (9, 'qp02ys', 'Jayanagar 4th Block', 12.9299, 77.5824, 1500, 'LOW', 'Core City'),
    (10, 'qp08gh', 'Yeshwantpur Circle', 13.0250, 77.5540, 2400, 'MEDIUM', 'Mid-Ring'),
    (11, 'qp08c1', 'Bellandur Ecospace', 12.9279, 77.6762, 3100, 'SEVERE', 'Mid-Ring'),
    (12, 'qp08dk', 'KR Puram Tin Factory', 12.9968, 77.6695, 3000, 'SEVERE', 'Mid-Ring'),
    (13, 'qp02ec', 'Electronic City Toll', 12.8452, 77.6602, 2900, 'HIGH', 'Periphery'),
    (14, 'qp02mj', 'Majestic Central Hub', 12.9767, 77.5713, 2700, 'HIGH', 'Core City'),
    (15, 'qp08mk', 'Mekhri Circle', 13.0127, 77.5830, 2300, 'MEDIUM', 'Core City'),
    (16, 'qp02hs', 'HSR Agara Junction', 12.9221, 77.6435, 2100, 'HIGH', 'Mid-Ring'),
    (17, 'qp08dm', 'Domlur Flyover', 12.9610, 77.6387, 1900, 'MEDIUM', 'Core City'),
    (18, 'qp02sj', 'Sarjapur Iblur Signal', 12.9196, 77.6612, 2600, 'SEVERE', 'Mid-Ring'),
    (19, 'qp02bg', 'Bannerghatta Meenakshi', 12.8772, 77.5955, 1800, 'MEDIUM', 'Periphery'),
    (20, 'qp08py', 'Peenya Industrial Hub', 13.0285, 77.5197, 2500, 'HIGH', 'Periphery'),
    (21, 'qp02vj', 'Vijayanagar TTMC', 12.9716, 77.5407, 2300, 'HIGH', 'Core City'),
]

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

def seed_zones():
    db_url = get_database_url()
    if not db_url:
        print("❌ DATABASE_URL not found.")
        sys.exit(1)

    try:
        import psycopg2
    except ImportError:
        print("Note: psycopg2 not installed in current environment. Use node src/scripts/seed_bangalore_zones.js or install psycopg2-binary.")
        sys.exit(1)

    print("Connecting to PostgreSQL...")
    is_local = "localhost" in db_url or "127.0.0.1" in db_url
    conn = psycopg2.connect(db_url, sslmode="disable" if is_local else "require")
    cur = conn.cursor()

    print("Clearing previous records and seeding 21 canonical Bangalore major zones...")
    cur.execute("DELETE FROM incident_violations;")
    cur.execute("DELETE FROM forecast_evaluation;")
    cur.execute("DELETE FROM daily_forecasts;")
    cur.execute("DELETE FROM prediction_logs;")
    cur.execute("DELETE FROM traffic_sensor_records;")
    cur.execute("DELETE FROM zones;")

    for zone in BANGALORE_ZONES:
        z_id, geohash, name, lat, lon, cap, level, tier = zone
        cur.execute("""
            INSERT INTO zones (id, geohash, junction_name, latitude, longitude, capacity, current_congestion_level, zone_tier)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s);
        """, (z_id, geohash, name, lat, lon, cap, level, tier))

    cur.execute("SELECT setval(pg_get_serial_sequence('zones', 'id'), COALESCE((SELECT MAX(id) FROM zones), 1));")
    conn.commit()
    print("✓ Successfully updated 21 Bangalore major zones in PostgreSQL!")

    cur.execute("SELECT id, geohash, junction_name, latitude, longitude, capacity FROM zones ORDER BY id ASC;")
    rows = cur.fetchall()
    print(f"\n--- Verified {len(rows)} Zones in PostgreSQL ---")
    for r in rows:
        print(f"Zone {str(r[0]).rjust(2)}: {r[2].ljust(25)} ({r[1]}) at [{r[3]}, {r[4]}] - Capacity: {r[5]}")

    cur.close()
    conn.close()

if __name__ == "__main__":
    seed_zones()
