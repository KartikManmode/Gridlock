"""Generate dated, week-wise synthetic Bangalore traffic datasets.

Outputs canonical weekly CSVs under gridlock_app/data/weekly/YYYY-Www.csv and
maintains _index.json with row counts, completeness, SHA-256 content hashes,
and synthetic share.

ASSUMPTION NOTE:
This generator synthesizes diurnal rush-hour curves, weekend dampening, weather
distribution, and small stochastic noise. Any ML model trained on these files
will learn the generator's encoded dynamics until real sensor weeks replace
the synthetic weeks.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")
SLOTS_PER_DAY = 96
DAYS_PER_WEEK = 7
CANONICAL_FIELDS = [
    "ts",
    "geohash",
    "demand",
    "vehicle_count",
    "temperature",
    "weather",
    "source",
]

BANGALORE_ZONES = [
    {
        "id": 1, "geohash": "qp02zt", "junction_name": "Silk Board Chokepoint",
        "latitude": 12.9177, "longitude": 77.6238, "capacity": 3500, "tier": "Core City",
        "road_type": "National Highway", "lanes": 4, "large_vehicles": "Allowed",
        "landmark": "Central Silk Board Junction", "morning_peak": 9.2, "evening_peak": 18.5, "base_scale": 1.25,
    },
    {
        "id": 2, "geohash": "qp02z1", "junction_name": "MG Road Junction",
        "latitude": 12.9756, "longitude": 77.6066, "capacity": 2200, "tier": "Core City",
        "road_type": "Arterial Boulevard", "lanes": 3, "large_vehicles": "Restricted",
        "landmark": "Trinity Metro Station", "morning_peak": 10.0, "evening_peak": 19.2, "base_scale": 1.05,
    },
    {
        "id": 3, "geohash": "qp08bj", "junction_name": "Indiranagar 100ft Rd",
        "latitude": 12.9784, "longitude": 77.6408, "capacity": 1800, "tier": "Mid-Ring",
        "road_type": "Commercial Corridor", "lanes": 2, "large_vehicles": "Not Allowed",
        "landmark": "12th Main Junction", "morning_peak": 9.5, "evening_peak": 19.8, "base_scale": 0.95,
    },
    {
        "id": 4, "geohash": "qp08gt", "junction_name": "Hebbal Flyover",
        "latitude": 13.0358, "longitude": 77.5970, "capacity": 3200, "tier": "Mid-Ring",
        "road_type": "Elevated Expressway", "lanes": 4, "large_vehicles": "Allowed",
        "landmark": "KIA Airport Corridor", "morning_peak": 8.8, "evening_peak": 18.0, "base_scale": 1.15,
    },
    {
        "id": 5, "geohash": "qp02zm", "junction_name": "Koramangala Sony World",
        "latitude": 12.9345, "longitude": 77.6266, "capacity": 2000, "tier": "Core City",
        "road_type": "Major Arterial", "lanes": 2, "large_vehicles": "Not Allowed",
        "landmark": "80 Feet Road Hub", "morning_peak": 9.6, "evening_peak": 19.0, "base_scale": 1.12,
    },
    {
        "id": 6, "geohash": "qp08fz", "junction_name": "Whitefield ITPL Hub",
        "latitude": 12.9855, "longitude": 77.7366, "capacity": 2800, "tier": "Periphery",
        "road_type": "IT Artery", "lanes": 3, "large_vehicles": "Allowed",
        "landmark": "ITPL Main Gate", "morning_peak": 9.0, "evening_peak": 17.8, "base_scale": 1.10,
    },
    {
        "id": 7, "geohash": "qp02zp", "junction_name": "BTM Layout 2nd Stage",
        "latitude": 12.9166, "longitude": 77.6101, "capacity": 1600, "tier": "Core City",
        "road_type": "Collector Arterial", "lanes": 2, "large_vehicles": "Not Allowed",
        "landmark": "Udupi Garden Signal", "morning_peak": 9.4, "evening_peak": 18.8, "base_scale": 0.88,
    },
    {
        "id": 8, "geohash": "qp08by", "junction_name": "Marathahalli Bridge",
        "latitude": 12.9592, "longitude": 77.6974, "capacity": 2500, "tier": "Mid-Ring",
        "road_type": "Outer Ring Road", "lanes": 3, "large_vehicles": "Allowed",
        "landmark": "HAL Old Airport Junction", "morning_peak": 9.1, "evening_peak": 18.3, "base_scale": 1.18,
    },
    {
        "id": 9, "geohash": "qp02ys", "junction_name": "Jayanagar 4th Block",
        "latitude": 12.9299, "longitude": 77.5824, "capacity": 1500, "tier": "Core City",
        "road_type": "Shopping District", "lanes": 2, "large_vehicles": "Not Allowed",
        "landmark": "Jayanagar BDA Complex", "morning_peak": 10.5, "evening_peak": 19.5, "base_scale": 0.78,
    },
    {
        "id": 10, "geohash": "qp08gh", "junction_name": "Yeshwantpur Circle",
        "latitude": 13.0250, "longitude": 77.5540, "capacity": 2400, "tier": "Mid-Ring",
        "road_type": "Transit Multi-modal", "lanes": 3, "large_vehicles": "Allowed",
        "landmark": "Yeshwantpur Railway Station", "morning_peak": 8.9, "evening_peak": 18.2, "base_scale": 0.98,
    },
    {
        "id": 11, "geohash": "qp08c1", "junction_name": "Bellandur Ecospace",
        "latitude": 12.9279, "longitude": 77.6762, "capacity": 3100, "tier": "Mid-Ring",
        "road_type": "Tech Corridor Expressway", "lanes": 4, "large_vehicles": "Allowed",
        "landmark": "Ecospace Business Park", "morning_peak": 9.0, "evening_peak": 18.4, "base_scale": 1.28,
    },
    {
        "id": 12, "geohash": "qp08dk", "junction_name": "KR Puram Tin Factory",
        "latitude": 12.9968, "longitude": 77.6695, "capacity": 3000, "tier": "Mid-Ring",
        "road_type": "Interstate Highway", "lanes": 4, "large_vehicles": "Allowed",
        "landmark": "Hanging Cable Bridge", "morning_peak": 8.7, "evening_peak": 18.6, "base_scale": 1.22,
    },
    {
        "id": 13, "geohash": "qp02ec", "junction_name": "Electronic City Toll",
        "latitude": 12.8452, "longitude": 77.6602, "capacity": 2900, "tier": "Periphery",
        "road_type": "Elevated Tollway", "lanes": 3, "large_vehicles": "Allowed",
        "landmark": "Phase 1 Infosys Gate", "morning_peak": 8.6, "evening_peak": 17.5, "base_scale": 1.14,
    },
    {
        "id": 14, "geohash": "qp02mj", "junction_name": "Majestic Central Hub",
        "latitude": 12.9767, "longitude": 77.5713, "capacity": 2700, "tier": "Core City",
        "road_type": "Central Transit Interchange", "lanes": 3, "large_vehicles": "Allowed",
        "landmark": "KSRTC Kempegowda Terminal", "morning_peak": 9.3, "evening_peak": 18.7, "base_scale": 1.10,
    },
    {
        "id": 15, "geohash": "qp08mk", "junction_name": "Mekhri Circle",
        "latitude": 13.0127, "longitude": 77.5830, "capacity": 2300, "tier": "Core City",
        "road_type": "VIP Corridor Underpass", "lanes": 3, "large_vehicles": "Restricted",
        "landmark": "Palace Grounds Gate", "morning_peak": 9.2, "evening_peak": 18.4, "base_scale": 0.94,
    },
    {
        "id": 16, "geohash": "qp02hs", "junction_name": "HSR Agara Junction",
        "latitude": 12.9221, "longitude": 77.6435, "capacity": 2100, "tier": "Mid-Ring",
        "road_type": "ORR Connector", "lanes": 3, "large_vehicles": "Allowed",
        "landmark": "Agara Lake Flyover", "morning_peak": 9.1, "evening_peak": 18.5, "base_scale": 1.08,
    },
    {
        "id": 17, "geohash": "qp08dm", "junction_name": "Domlur Flyover",
        "latitude": 12.9610, "longitude": 77.6387, "capacity": 1900, "tier": "Core City",
        "road_type": "Intermediate Ring Road", "lanes": 2, "large_vehicles": "Not Allowed",
        "landmark": "Embassy GolfLinks Access", "morning_peak": 9.4, "evening_peak": 18.9, "base_scale": 0.98,
    },
    {
        "id": 18, "geohash": "qp02sj", "junction_name": "Sarjapur Iblur Signal",
        "latitude": 12.9196, "longitude": 77.6612, "capacity": 2600, "tier": "Mid-Ring",
        "road_type": "Outer Ring Confluence", "lanes": 3, "large_vehicles": "Allowed",
        "landmark": "Iblur Army Camp Junction", "morning_peak": 9.1, "evening_peak": 18.7, "base_scale": 1.20,
    },
    {
        "id": 19, "geohash": "qp02bg", "junction_name": "Bannerghatta Meenakshi",
        "latitude": 12.8772, "longitude": 77.5955, "capacity": 1800, "tier": "Periphery",
        "road_type": "Suburban Highway", "lanes": 2, "large_vehicles": "Allowed",
        "landmark": "Meenakshi Mall Cross", "morning_peak": 9.0, "evening_peak": 18.3, "base_scale": 0.86,
    },
    {
        "id": 20, "geohash": "qp08py", "junction_name": "Peenya Industrial Hub",
        "latitude": 13.0285, "longitude": 77.5197, "capacity": 2500, "tier": "Periphery",
        "road_type": "Heavy Industrial Arterial", "lanes": 3, "large_vehicles": "Allowed",
        "landmark": "Peenya 1st Stage Circle", "morning_peak": 8.5, "evening_peak": 17.6, "base_scale": 1.02,
    },
    {
        "id": 21, "geohash": "qp02vj", "junction_name": "Vijayanagar TTMC",
        "latitude": 12.9716, "longitude": 77.5407, "capacity": 2300, "tier": "Core City",
        "road_type": "Transit Multi-modal Artery", "lanes": 3, "large_vehicles": "Allowed",
        "landmark": "Vijayanagar Metro & Bus Terminal", "morning_peak": 9.3, "evening_peak": 18.8, "base_scale": 1.05,
    },
]

# Simple, documented weekday vs weekend multipliers (Monday=0 .. Sunday=6)
DOW_MULTIPLIERS = {
    0: {"overall": 0.98, "morning": 1.00, "evening": 0.98, "morning_shift_h": 0.0},
    1: {"overall": 1.02, "morning": 1.02, "evening": 1.01, "morning_shift_h": 0.0},
    2: {"overall": 1.03, "morning": 1.03, "evening": 1.02, "morning_shift_h": 0.0},
    3: {"overall": 1.03, "morning": 1.02, "evening": 1.03, "morning_shift_h": 0.0},
    4: {"overall": 1.00, "morning": 0.97, "evening": 1.06, "morning_shift_h": 0.2},
    5: {"overall": 0.84, "morning": 0.58, "evening": 0.90, "morning_shift_h": 0.8},
    6: {"overall": 0.72, "morning": 0.35, "evening": 0.78, "morning_shift_h": 1.3},
}


def derive_week_seed(base_seed: int, iso_week: str) -> int:
    """Deterministically derive a per-week integer seed from base_seed and YYYY-Www."""
    digest = hashlib.sha256(f"{base_seed}:{iso_week}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def iso_week_label(d: date) -> str:
    iso_year, iso_wk, _ = d.isocalendar()
    return f"{iso_year}-W{iso_wk:02d}"


def write_zones_csv(zones_path: Path) -> None:
    """Persist canonical static zone attributes to data/zones.csv."""
    zones_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "zone_id", "geohash", "junction_name", "latitude", "longitude",
        "capacity", "zone_tier", "road_type", "lanes", "large_vehicles", "landmark",
    ]
    with zones_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for z in BANGALORE_ZONES:
            writer.writerow({
                "zone_id": z["id"],
                "geohash": z["geohash"],
                "junction_name": z["junction_name"],
                "latitude": z["latitude"],
                "longitude": z["longitude"],
                "capacity": z["capacity"],
                "zone_tier": z["tier"],
                "road_type": z["road_type"],
                "lanes": z["lanes"],
                "large_vehicles": z["large_vehicles"],
                "landmark": z["landmark"],
            })


def generate_week_rows(week_monday: date, week_seed: int, week_idx: int) -> list[dict]:
    """Generate 14,112 canonical rows (7 days x 96 slots x 21 zones) for one ISO week."""
    rng = random.Random(week_seed)
    rows: list[dict] = []

    # Gentle seasonal cooling & rain taper from Oct to Nov across weeks
    seasonal_temp_offset = -0.35 * week_idx
    rain_prob = max(0.25, 0.65 - 0.04 * week_idx)

    for day_offset in range(DAYS_PER_WEEK):
        cur_date = week_monday + timedelta(days=day_offset)
        dow = cur_date.weekday()
        dow_cfg = DOW_MULTIPLIERS[dow]

        # Correlated daily demand drift so adjacent days/weeks carry realistic variance
        daily_noise = rng.uniform(-0.02, 0.02)

        for slot in range(SLOTS_PER_DAY):
            h = slot // 4
            m = (slot % 4) * 15
            dt_ist = datetime(cur_date.year, cur_date.month, cur_date.day, h, m, 0, tzinfo=IST)
            ts_iso = dt_ist.isoformat()
            time_float = h + m / 60.0

            temp_c = 19.0 + seasonal_temp_offset + 11.0 * math.exp(-((time_float - 14.5) ** 2) / 28.0)
            temp_c += rng.uniform(-0.8, 0.8)

            if 15.0 <= time_float <= 18.5 and rng.random() < rain_prob:
                weather = "Rainy"
            elif 5.0 <= time_float <= 7.5 and rng.random() < 0.40:
                weather = "Foggy"
            else:
                weather = "Sunny"

            for zone in BANGALORE_ZONES:
                m_peak = zone["morning_peak"] + dow_cfg["morning_shift_h"]
                e_peak = zone["evening_peak"]
                scale = zone["base_scale"]

                morning_wave = dow_cfg["morning"] * math.exp(-((time_float - m_peak) ** 2) / 3.2)
                evening_wave = dow_cfg["evening"] * math.exp(-((time_float - e_peak) ** 2) / 4.0)
                midday_flow = 0.18 * math.exp(-((time_float - 13.5) ** 2) / 16.0)
                night_floor = 0.04 if time_float < 5.5 or time_float > 23.0 else 0.12

                raw_demand = night_floor + midday_flow + (
                    0.62 * scale * max(morning_wave, evening_wave * 1.08)
                )
                raw_demand = raw_demand * dow_cfg["overall"] + daily_noise

                if weather == "Rainy":
                    if zone["tier"] == "Core City":
                        raw_demand *= 0.94
                    else:
                        raw_demand *= 1.08

                raw_demand += rng.uniform(-0.025, 0.025)
                clipped = max(0.02, min(0.98, raw_demand))
                cap = zone["capacity"]
                vehicle_count = int(round(clipped * cap))
                final_demand = max(0.0, min(1.0, vehicle_count / cap))

                rows.append({
                    "ts": ts_iso,
                    "geohash": zone["geohash"],
                    "demand": f"{final_demand:.6f}",
                    "vehicle_count": vehicle_count,
                    "temperature": f"{temp_c:.2f}",
                    "weather": weather,
                    "source": "synthetic",
                })

    return rows


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_weekly_index(weekly_dir: Path, known_geohashes: list[str], now_ist: datetime | None = None) -> dict:
    """Scan weekly/*.csv files and build _index.json metadata."""
    if now_ist is None:
        now_ist = datetime.now(IST)

    expected_rows = len(known_geohashes) * SLOTS_PER_DAY * DAYS_PER_WEEK
    weeks_meta = []

    for csv_path in sorted(weekly_dir.glob("*-W*.csv")):
        week_label = csv_path.stem
        year_str, wk_str = week_label.split("-W")
        monday_date = date.fromisocalendar(int(year_str), int(wk_str), 1)
        start_dt = datetime(monday_date.year, monday_date.month, monday_date.day, 0, 0, 0, tzinfo=IST)
        end_dt = start_dt + timedelta(days=6, hours=23, minutes=45)

        seen_pairs: set[tuple[str, str]] = set()
        row_count = 0
        synthetic_rows = 0
        sensor_rows = 0
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                row_count += 1
                seen_pairs.add((row["geohash"], row["ts"]))
                if row.get("source") == "sensor":
                    sensor_rows += 1
                else:
                    synthetic_rows += 1

        missing_slots = max(0, expected_rows - len(seen_pairs))
        completeness = round(len(seen_pairs) / expected_rows, 6) if expected_rows else 0.0
        status = "closed" if now_ist > end_dt else "open"
        synthetic_share = round(synthetic_rows / row_count, 6) if row_count else 0.0

        weeks_meta.append({
            "week": week_label,
            "file": csv_path.name,
            "start_ts": start_dt.isoformat(),
            "end_ts": end_dt.isoformat(),
            "status": status,
            "row_count": row_count,
            "expected_rows": expected_rows,
            "missing_slots": missing_slots,
            "completeness": completeness,
            "content_hash": file_sha256(csv_path),
            "synthetic_rows": synthetic_rows,
            "sensor_rows": sensor_rows,
            "synthetic_share": synthetic_share,
        })

    index_payload = {
        "generated_at": now_ist.isoformat(),
        "timezone": "Asia/Kolkata",
        "zones_count": len(known_geohashes),
        "expected_rows_per_week": expected_rows,
        "weeks": weeks_meta,
    }
    index_path = weekly_dir / "_index.json"
    with index_path.open("w", encoding="utf-8") as f:
        json.dump(index_payload, f, indent=2)
    return index_payload


def generate_bangalore_datasets(
    start_date_str: str = "2026-10-05",
    weeks: int = 8,
    base_seed: int = 42,
    output_dir: Path | None = None,
    zones_csv: Path | None = None,
) -> dict:
    repo_root = Path(__file__).resolve().parent.parent
    output_dir = output_dir or (repo_root / "gridlock_app/data/weekly")
    zones_csv = zones_csv or (repo_root / "gridlock_app/data/zones.csv")
    output_dir.mkdir(parents=True, exist_ok=True)

    write_zones_csv(zones_csv)

    start_d = datetime.strptime(start_date_str, "%Y-%m-%d").date()
    # Align to Monday of that ISO week
    start_monday = start_d - timedelta(days=start_d.weekday())

    for week_idx in range(weeks):
        week_monday = start_monday + timedelta(days=7 * week_idx)
        wk_label = iso_week_label(week_monday)
        wk_seed = derive_week_seed(base_seed, wk_label)
        rows = generate_week_rows(week_monday, wk_seed, week_idx)

        out_path = output_dir / f"{wk_label}.csv"
        with out_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CANONICAL_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        print(f"Generated {wk_label}: {len(rows)} rows (seed={wk_seed}) -> {out_path}")

    index_payload = build_weekly_index(output_dir, [z["geohash"] for z in BANGALORE_ZONES])
    print(f"Updated index: {output_dir / '_index.json'} ({len(index_payload['weeks'])} weeks)")
    return index_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate dated week-wise synthetic Bangalore traffic datasets.")
    parser.add_argument("--start-date", default="2026-10-05", help="Monday start date (YYYY-MM-DD, default 2026-10-05).")
    parser.add_argument("--weeks", type=int, default=8, help="Number of ISO weeks to generate (default 8).")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed (default 42).")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory for weekly CSVs.")
    parser.add_argument("--zones-csv", type=Path, default=None, help="Path for zones.csv.")
    args = parser.parse_args()

    generate_bangalore_datasets(
        start_date_str=args.start_date,
        weeks=args.weeks,
        base_seed=args.seed,
        output_dir=args.output_dir,
        zones_csv=args.zones_csv,
    )


if __name__ == "__main__":
    main()
