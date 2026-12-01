"""Shared weekly CSV index builder for Gridlock weekly datasets."""

from __future__ import annotations

import csv
import hashlib
import json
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


def parse_iso_week_bounds(week_label: str) -> tuple[datetime, datetime]:
    """Return inclusive IST start (Mon 00:00) and end (Sun 23:45) for YYYY-Www."""
    parts = week_label.strip().split("-W")
    if len(parts) != 2:
        raise ValueError(f"Invalid ISO week format '{week_label}'; expected YYYY-Www.")
    year_num, week_num = int(parts[0]), int(parts[1])
    monday = date.fromisocalendar(year_num, week_num, 1)
    start_dt = datetime(monday.year, monday.month, monday.day, 0, 0, 0, tzinfo=IST)
    end_dt = start_dt + timedelta(days=6, hours=23, minutes=45)
    return start_dt, end_dt


def load_known_geohashes(zones_csv: Path) -> list[str]:
    """Load ordered list of known geohashes from data/zones.csv."""
    with zones_csv.open("r", encoding="utf-8", newline="") as f:
        return [row["geohash"].strip() for row in csv.DictReader(f) if row.get("geohash")]


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def refresh_weekly_index(
    weekly_dir: Path,
    zones_csv: Path,
    now_ist: datetime | None = None,
) -> dict:
    """Rebuild _index.json across all YYYY-Www.csv files in weekly_dir."""
    if now_ist is None:
        now_ist = datetime.now(IST)

    geohashes = load_known_geohashes(zones_csv)
    expected_rows = len(geohashes) * SLOTS_PER_DAY * DAYS_PER_WEEK
    weeks_meta = []

    for csv_path in sorted(weekly_dir.glob("*-W*.csv")):
        week_label = csv_path.stem
        start_dt, end_dt = parse_iso_week_bounds(week_label)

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

    payload = {
        "generated_at": now_ist.isoformat(),
        "timezone": "Asia/Kolkata",
        "zones_count": len(geohashes),
        "expected_rows_per_week": expected_rows,
        "weeks": weeks_meta,
    }
    index_path = weekly_dir / "_index.json"
    tmp_path = weekly_dir / "_index.json.tmp"
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    tmp_path.replace(index_path)
    return payload
