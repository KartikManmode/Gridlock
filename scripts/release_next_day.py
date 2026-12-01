"""Demo batch feeder: release one synthetic day into POST /api/data/daily
with source=synthetic, then run the daily job (`python -m jobs.daily --date D`).

Usage:
    python scripts/release_next_day.py --date 2026-11-30
    python scripts/release_next_day.py  # releases next day after state / latest weekly row
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import urllib.request
from datetime import date, datetime, timedelta
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.generate_bangalore_dataset import (
    BANGALORE_ZONES,
    DOW_MULTIPLIERS,
    IST,
    SLOTS_PER_DAY,
    derive_week_seed,
    generate_week_rows,
    iso_week_label,
)


def build_synthetic_day_rows(target_date: date, weekly_dir: Path, base_seed: int = 42) -> list[dict]:
    """Return 21 x 96 canonical rows for `target_date` from existing weekly CSV or generator."""
    wk_label = iso_week_label(target_date)
    wk_csv = weekly_dir / f"{wk_label}.csv"
    target_prefix = target_date.isoformat()

    if wk_csv.exists():
        rows = []
        with wk_csv.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if row["ts"].startswith(target_prefix):
                    rows.append({
                        "ts": row["ts"],
                        "geohash": row["geohash"],
                        "demand": float(row["demand"]),
                        "vehicle_count": int(row["vehicle_count"]),
                        "temperature": float(row["temperature"]),
                        "weather": row["weather"],
                        "source": "synthetic",
                    })
        if len(rows) == len(BANGALORE_ZONES) * SLOTS_PER_DAY:
            return rows

    # Generate the full ISO week deterministically and slice target_date
    monday = target_date - timedelta(days=target_date.weekday())
    # Derive week_idx relative to 2026-10-05 anchor
    anchor_monday = date(2026, 10, 5)
    week_idx = max(0, (monday - anchor_monday).days // 7)
    wk_seed = derive_week_seed(base_seed, wk_label)
    week_rows = generate_week_rows(monday, wk_seed, week_idx)
    return [
        {
            "ts": r["ts"],
            "geohash": r["geohash"],
            "demand": float(r["demand"]),
            "vehicle_count": int(r["vehicle_count"]),
            "temperature": float(r["temperature"]),
            "weather": r["weather"],
            "source": "synthetic",
        }
        for r in week_rows
        if r["ts"].startswith(target_prefix)
    ]


def determine_next_date(state_file: Path, weekly_dir: Path) -> date:
    if state_file.exists():
        data = json.loads(state_file.read_text(encoding="utf-8"))
        last_d = date.fromisoformat(data["last_released_date"])
        return last_d + timedelta(days=1)

    index_path = weekly_dir / "_index.json"
    if index_path.exists():
        idx = json.loads(index_path.read_text(encoding="utf-8"))
        closed = [w for w in idx.get("weeks", []) if w.get("status") == "closed"]
        if closed:
            end_ts = datetime.fromisoformat(closed[-1]["end_ts"])
            return end_ts.date() + timedelta(days=1)
    return date(2026, 11, 30)


def post_daily_batch(backend_url: str, sensor_key: str, target_date: date, rows: list[dict]) -> dict:
    url = f"{backend_url.rstrip('/')}/api/data/daily"
    payload = json.dumps({"date": target_date.isoformat(), "readings": rows}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "X-Sensor-Key": sensor_key,
        },
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv(REPO_ROOT / "gridlock_app/.env", override=False)
    except ImportError:
        pass

    data_dir = REPO_ROOT / "gridlock_app/data"
    parser = argparse.ArgumentParser(description="Release one synthetic day into POST /api/data/daily and run jobs.daily.")
    parser.add_argument("--date", default=None, help="IST date YYYY-MM-DD (default: next unreleased day).")
    parser.add_argument("--backend-url", default=os.environ.get("BACKEND_URL", "http://127.0.0.1:8000"))
    parser.add_argument("--sensor-key", default=os.environ.get("SENSOR_API_KEY", ""))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-daily-job", action="store_true", help="Only POST daily batch without invoking jobs.daily.")
    parser.add_argument(
        "--state-file",
        type=Path,
        default=data_dir / ".release_state.json",
    )
    args = parser.parse_args()

    weekly_dir = data_dir / "weekly"
    target_date = (
        date.fromisoformat(args.date)
        if args.date
        else determine_next_date(args.state_file, weekly_dir)
    )

    rows = build_synthetic_day_rows(target_date, weekly_dir, base_seed=args.seed)
    if not args.sensor_key:
        raise SystemExit("Error: SENSOR_API_KEY (or --sensor-key) is required to POST /api/data/daily.")

    ingest_res = post_daily_batch(args.backend_url, args.sensor_key, target_date, rows)
    print(
        f"[release_next_day] Released {target_date.isoformat()} ({len(rows)} rows, source=synthetic) -> "
        f"accepted={ingest_res.get('accepted_count')}, input_quality={ingest_res.get('input_quality')}"
    )

    args.state_file.write_text(
        json.dumps({"last_released_date": target_date.isoformat()}, indent=2),
        encoding="utf-8",
    )

    if not args.skip_daily_job:
        ml_dir = REPO_ROOT / "gridlock_app/ml_service"
        subprocess.run(
            [sys.executable, "-m", "jobs.daily", "--date", target_date.isoformat()],
            cwd=str(ml_dir),
            check=True,
        )


if __name__ == "__main__":
    main()
