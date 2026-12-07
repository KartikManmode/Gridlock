"""Unit and end-to-end simulation tests for v3 Day-Ahead jobs & promotion:
- IST/UTC ISO week boundary export
- Forward-chaining zero-leakage check
- Daily validation, evaluation, and 3-day drift flag
- Daily job idempotence, official forecast immutability, stale_input, and fallback_baseline
- Weekly champion/challenger promotion, rejection, and rollback
"""

from __future__ import annotations

import csv
import json
import shutil
import sys
import tempfile
import unittest
from datetime import date, datetime, timezone
from pathlib import Path
from unittest import mock

ML_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ML_ROOT.parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.features import IST
from jobs.daily import (
    compute_baseline_fallback_day,
    evaluate_predictions_against_actuals,
    run_daily_job,
    update_drift_state,
    validate_daily_readings,
)
from jobs.export_week import rows_to_canonical_csv
from jobs.weekly_index import CANONICAL_FIELDS, parse_iso_week_bounds, refresh_weekly_index
from jobs.weekly_retrain import (
    rollback_version,
    run_weekly_retrain,
    should_promote_challenger,
)
from registry.storage import LocalModelStorage
from scripts.generate_bangalore_dataset import derive_week_seed, generate_week_rows
from training.data import get_closed_weeks, load_weeks_dataframe
from training.evaluate import evaluate_forward_chaining


class TestPhase5And6Jobs(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp())
        self.zones_csv = ML_ROOT.parent / "data" / "zones.csv"
        self.real_weekly_dir = ML_ROOT.parent / "data" / "weekly"

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_ist_utc_week_boundary_export(self) -> None:
        s48, e48 = parse_iso_week_bounds("2026-W48")
        s49, _ = parse_iso_week_bounds("2026-W49")
        dt_w48_end = datetime(2026, 11, 29, 18, 15, tzinfo=timezone.utc).astimezone(s48.tzinfo)
        dt_w49_start = datetime(2026, 11, 29, 18, 30, tzinfo=timezone.utc).astimezone(s49.tzinfo)
        self.assertEqual(dt_w48_end, e48)
        self.assertEqual(dt_w49_start, s49)

        out_csv = self.tmp_dir / "2026-W49.csv"
        cnt = rows_to_canonical_csv(
            [
                {
                    "recorded_at": "2026-11-29T18:30:00Z",
                    "geohash": "qp02zt",
                    "capacity": 3500,
                    "vehicle_count": 700,
                    "weather_condition": "Sunny",
                    "temperature": 21.0,
                    "source": "sensor",
                }
            ],
            out_csv,
        )
        self.assertEqual(cnt, 1)
        content = out_csv.read_text(encoding="utf-8")
        self.assertIn("2026-11-30T00:00:00+05:30", content)

    def test_day_ahead_promotion_and_rejection_gates(self) -> None:
        ok, _ = should_promote_challenger(
            challenger_mae=0.015,
            challenger_rmse=0.019,
            best_baseline_name="zone_dow_slot_mean",
            best_baseline_mae=0.0165,
            best_baseline_rmse=0.0209,
            champion_mae=0.0152,
        )
        self.assertTrue(ok)

        bad_champ, reason = should_promote_challenger(
            challenger_mae=0.0160,
            challenger_rmse=0.020,
            best_baseline_name="zone_dow_slot_mean",
            best_baseline_mae=0.0165,
            best_baseline_rmse=0.0209,
            champion_mae=0.0150,
        )
        self.assertFalse(bad_champ)
        self.assertIn("exceeds champion threshold", reason)

        bad_base, reason2 = should_promote_challenger(
            challenger_mae=0.0172,
            challenger_rmse=0.0217,
            best_baseline_name="zone_dow_slot_mean",
            best_baseline_mae=0.0166,
            best_baseline_rmse=0.0209,
            champion_mae=None,
        )
        self.assertFalse(bad_base)
        self.assertIn("did not beat best baseline", reason2)

    def test_daily_validation_eval_drift_and_baseline_fallback(self) -> None:
        val = validate_daily_readings(
            [
                {"recorded_at": "2026-11-30T03:45:00Z", "geohash": "qp02zt", "capacity": 3500, "vehicle_count": 1000},
                {"recorded_at": "2026-11-30T03:47:00Z", "geohash": "qp02zt", "capacity": 3500, "vehicle_count": 1000},
                {"recorded_at": "2026-11-30T04:00:00Z", "geohash": "qp02zt", "capacity": 3500, "vehicle_count": 9999},
            ],
            expected_zones=1,
        )
        self.assertEqual(val["valid_rows"], 1)
        self.assertEqual(len(val["invalid_rows"]), 2)
        self.assertEqual(val["input_quality"], "degraded")

        aggs, overall_mae = evaluate_predictions_against_actuals([
            {"zone_id": 1, "predicted_demand": 0.60, "actual_demand": 0.50, "model_version": "m1"},
            {"zone_id": 1, "predicted_demand": 0.40, "actual_demand": 0.30, "model_version": "m1"},
        ])
        self.assertEqual(aggs[0]["horizon_bucket"], "D+1")
        self.assertAlmostEqual(overall_mae, 0.10, places=5)
        self.assertAlmostEqual(aggs[0]["bias"], 0.10, places=5)

        drift = {"drift_detected": False, "consecutive_drift_days": 0}
        for d in (1, 2):
            drift = update_drift_state(drift, date(2026, 12, d), daily_mae=0.04, validation_mae=0.02)
            self.assertFalse(drift["drift_detected"])
        drift = update_drift_state(drift, date(2026, 12, 3), daily_mae=0.04, validation_mae=0.02)
        self.assertTrue(drift["drift_detected"])
        self.assertEqual(drift["consecutive_drift_days"], 3)

        fb = compute_baseline_fallback_day(
            date(2026, 12, 1),
            [
                {
                    "zone_id": 1,
                    "geohash": "qp02zt",
                    "day_d_values": [0.42] + [None] * 95,
                    "day_d_minus_6_values": [0.55] + [None] * 95,
                }
            ],
        )
        self.assertEqual(fb["model_source"], "fallback_baseline")
        self.assertIn("ml_service_unreachable", fb["fallback_features_used"])
        self.assertAlmostEqual(fb["results"][0]["points"][0]["predicted"], 0.55, places=4)
        self.assertEqual(fb["results"][0]["points"][1]["predicted"], 0.35)

    def test_run_daily_job_idempotence_stale_and_fallback(self) -> None:
        official_store: dict[tuple[str, str, int], dict] = {}
        day_d = date(2026, 12, 1)
        d_plus_1 = (day_d.fromordinal(day_d.toordinal() + 1)).isoformat()

        class FakeCursor:
            def __init__(self) -> None:
                self._rows = []
                self._one = None
                self.rowcount = 0

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def execute(self, sql: str, params=None) -> None:
                self.rowcount = 0
                norm = " ".join(sql.split())
                if "SELECT id, geohash, capacity FROM zones" in norm:
                    self._rows = [(1, "qp02zt", 3500)]
                elif "SELECT COUNT(*), MAX(model_version), MAX(model_source) FROM daily_forecasts" in norm:
                    existing = [v for k, v in official_store.items() if k[0] == d_plus_1]
                    self._one = (
                        len(existing),
                        existing[0]["model_version"] if existing else None,
                        existing[0]["model_source"] if existing else None,
                    )
                elif "SELECT COUNT(*) FROM daily_forecasts WHERE target_date" in norm:
                    existing = [v for k, v in official_store.items() if k[0] == d_plus_1]
                    self._one = (len(existing),)
                elif "INSERT INTO daily_forecasts" in norm:
                    t_date, issued_at, m_ver, m_src, zid, gh, slot, pred, p10, p90, conf, stale, qual, fb = params
                    key = (t_date.isoformat(), gh, int(slot))
                    if key not in official_store:
                        official_store[key] = {
                            "model_version": m_ver,
                            "model_source": m_src,
                            "predicted": pred,
                            "stale_input": stale,
                            "input_quality": qual,
                            "fallback_features_used": fb,
                        }
                        self.rowcount = 1
                else:
                    self._rows = []
                    self._one = None

            def fetchall(self):
                return self._rows

            def fetchone(self):
                return self._one

        class FakeConn:
            def cursor(self):
                return FakeCursor()

            def commit(self):
                pass

            def close(self):
                pass

        fake_psycopg2 = mock.MagicMock()
        fake_psycopg2.connect.return_value = FakeConn()
        storage = LocalModelStorage(self.tmp_dir / "daily_reg")
        weekly_dir = self.tmp_dir / "daily_weekly"
        weekly_dir.mkdir(parents=True, exist_ok=True)

        with mock.patch.dict(sys.modules, {"psycopg2": fake_psycopg2}), \
             mock.patch("jobs.daily.export_week", return_value={"exported_rows": 0}), \
             mock.patch("jobs.daily.call_ml_forecast_day", side_effect=OSError("connection refused")):
            res1 = run_daily_job(
                target_date=day_d,
                weekly_dir=weekly_dir,
                zones_csv=self.zones_csv,
                storage=storage,
                database_url="postgresql://mock/test",
                ml_service_url="http://127.0.0.1:19999",
            )
            self.assertTrue(res1["stale_input"])
            self.assertEqual(res1["input_quality"], "degraded")
            self.assertEqual(res1["forecast_model_source"], "fallback_baseline")
            self.assertEqual(res1["official_rows_inserted"], 96)
            self.assertEqual(res1["official_total_for_tomorrow"], 96)
            self.assertIn("day_d_mean", res1["fallback_features_used"])

            # Re-run same date D: official forecast must not be overwritten or duplicated
            res2 = run_daily_job(
                target_date=day_d,
                weekly_dir=weekly_dir,
                zones_csv=self.zones_csv,
                storage=storage,
                database_url="postgresql://mock/test",
                ml_service_url="http://127.0.0.1:19999",
            )
            self.assertEqual(res2["official_rows_inserted"], 0)
            self.assertEqual(res2["official_total_for_tomorrow"], 96)
            self.assertEqual(len(official_store), 96)

    def test_simulated_week_zero_leakage_retrain_rejection_and_rollback(self) -> None:
        weekly_dir = self.tmp_dir / "weekly"
        weekly_dir.mkdir(parents=True, exist_ok=True)
        for wk in ("2026-W45", "2026-W46", "2026-W47", "2026-W48"):
            shutil.copy2(self.real_weekly_dir / f"{wk}.csv", weekly_dir / f"{wk}.csv")

        rows_w49 = generate_week_rows(date(2026, 11, 30), derive_week_seed(42, "2026-W49"), week_idx=8)
        with (weekly_dir / "2026-W49.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CANONICAL_FIELDS)
            writer.writeheader()
            writer.writerows(rows_w49)

        sim_now = datetime(2026, 12, 7, 1, 0, tzinfo=IST)
        idx = refresh_weekly_index(weekly_dir, self.zones_csv, now_ist=sim_now)
        self.assertEqual(len(idx["weeks"]), 5)

        df, _, _ = load_weeks_dataframe(weekly_dir, self.zones_csv, closed_only=False)
        closed_stub = [{**w, "status": "closed"} for w in idx["weeks"]]
        fc_res = evaluate_forward_chaining(df, closed_stub, min_prior_weeks=3)
        for fold in fc_res["folds"]:
            for tw in fold["train_weeks"]:
                self.assertLess(tw, fold["test_week"])

        storage = LocalModelStorage(self.tmp_dir / "registry")
        from training.train import train_and_evaluate

        w48_only = self.tmp_dir / "w48_only"
        w48_only.mkdir()
        for wk in ("2026-W46", "2026-W47", "2026-W48"):
            shutil.copy2(weekly_dir / f"{wk}.csv", w48_only / f"{wk}.csv")
        refresh_weekly_index(w48_only, self.zones_csv, now_ist=sim_now)
        out_w48 = self.tmp_dir / "out_w48"
        m48 = train_and_evaluate(
            weekly_dir=w48_only,
            zones_csv=self.zones_csv,
            output_dir=out_w48,
            model_version="model_2026-W48",
            skip_eval=True,
        )
        storage.save_version(
            "model_2026-W48",
            (out_w48 / "model_bundle.pkl").read_bytes(),
            m48,
            json.loads((out_w48 / "metrics.json").read_text(encoding="utf-8")),
        )
        storage.set_current_version("model_2026-W48")

        # 1. Verify challenger rejection when gate is not passed (1-week weak challenger keeps champion)
        res_reject = run_weekly_retrain(
            target_week="2026-W49",
            weekly_dir=weekly_dir,
            zones_csv=self.zones_csv,
            storage=storage,
            challenger_train_weeks=1,
            skip_export=True,
            as_of_ist=sim_now,
        )
        self.assertFalse(res_reject["promoted"])
        self.assertEqual(storage.get_current_version(), "model_2026-W48")

        # 2. Verify promotion when gate passes (simulate beat-baseline check returning True)
        with mock.patch("jobs.weekly_retrain.should_promote_challenger", return_value=(True, "mocked pass")):
            res_promote = run_weekly_retrain(
                target_week="2026-W49",
                weekly_dir=weekly_dir,
                zones_csv=self.zones_csv,
                storage=storage,
                skip_export=True,
                as_of_ist=sim_now,
            )
        self.assertTrue(res_promote["promoted"], res_promote)
        self.assertEqual(storage.get_current_version(), "model_2026-W49")

        # 3. Verify rollback returns pointer cleanly
        rb = rollback_version("model_2026-W48", storage=storage)
        self.assertEqual(rb["status"], "rolled_back")
        self.assertEqual(storage.get_current_version(), "model_2026-W48")

    def test_render_hostport_url_normalization(self) -> None:
        from jobs.http_client import normalize_service_url

        self.assertEqual(normalize_service_url("gridlock-ml:10000"), "http://gridlock-ml:10000")
        self.assertEqual(normalize_service_url("https://gridlock-ml.onrender.com/"), "https://gridlock-ml.onrender.com")
        self.assertEqual(normalize_service_url("http://127.0.0.1:8001/"), "http://127.0.0.1:8001")


if __name__ == "__main__":
    unittest.main()
