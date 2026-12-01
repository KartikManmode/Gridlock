"""Convert legacy bangalore_traffic_dataset.csv (Day 48/49) to canonical dated schema.

Intended solely for inspection/comparison. Legacy rows are tagged source=synthetic
and must NOT be added to weekly training files.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")
CANONICAL_FIELDS = [
    "ts",
    "geohash",
    "demand",
    "vehicle_count",
    "temperature",
    "weather",
    "source",
]


def load_zone_capacities(zones_csv: Path) -> dict[str, int]:
    """Load geohash -> capacity mapping from zones.csv."""
    capacities: dict[str, int] = {}
    with zones_csv.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            capacities[row["geohash"].strip()] = int(row["capacity"])
    return capacities


def convert_legacy(
    input_path: Path,
    output_path: Path,
    zones_csv: Path,
    anchor_date: str = "2026-11-23",
) -> int:
    """Convert Day 48/49 rows into ISO-8601 IST canonical rows."""
    anchor = datetime.strptime(anchor_date, "%Y-%m-%d").date()
    capacities = load_zone_capacities(zones_csv)

    converted_rows = []
    with input_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            geohash = row["geohash"].strip()
            if geohash not in capacities:
                raise ValueError(f"Unknown geohash in legacy CSV: {geohash}")

            day_num = int(row["day"])
            hour_str, minute_str = row["timestamp"].strip().split(":")
            day_offset = day_num - 48
            target_date = anchor + timedelta(days=day_offset)
            dt_ist = datetime(
                target_date.year,
                target_date.month,
                target_date.day,
                int(hour_str),
                int(minute_str),
                0,
                tzinfo=IST,
            )

            cap = capacities[geohash]
            raw_demand = min(1.0, max(0.0, float(row["demand"])))
            vehicle_count = int(round(raw_demand * cap))
            demand = min(1.0, max(0.0, vehicle_count / cap))

            converted_rows.append(
                {
                    "ts": dt_ist.isoformat(),
                    "geohash": geohash,
                    "demand": f"{demand:.6f}",
                    "vehicle_count": vehicle_count,
                    "temperature": f"{float(row['Temperature']):.2f}",
                    "weather": row["Weather"].strip(),
                    "source": "synthetic",
                }
            )

    converted_rows.sort(key=lambda r: (r["ts"], r["geohash"]))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CANONICAL_FIELDS)
        writer.writeheader()
        writer.writerows(converted_rows)

    return len(converted_rows)


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Convert legacy Day 48/49 CSV to dated canonical CSV.")
    parser.add_argument(
        "--anchor-date",
        default="2026-11-23",
        help="ISO date (YYYY-MM-DD) for Day 48 (default: Monday 2026-11-23).",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=repo_root / "gridlock_app/data/legacy/bangalore_traffic_dataset.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=repo_root / "gridlock_app/data/legacy/bangalore_traffic_legacy_dated.csv",
    )
    parser.add_argument(
        "--zones",
        type=Path,
        default=repo_root / "gridlock_app/data/zones.csv",
    )
    args = parser.parse_args()

    count = convert_legacy(args.input, args.output, args.zones, args.anchor_date)
    print(f"Converted {count} legacy rows -> {args.output} (anchor Day 48 = {args.anchor_date})")


if __name__ == "__main__":
    main()
