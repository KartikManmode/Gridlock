"""Unit tests for v3 Phase 2 day-ahead feature parity, zero leakage, and intervals."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from app.blend import compute_interval_and_confidence, fit_hour_interval_quantiles
from app.features import (
    ClimatologyStore,
    FEATURE_COLUMNS,
    MAX_DEMAND,
    MIN_DEMAND,
    SlotProfileStore,
    build_feature_matrix,
    build_serving_day_rows,
)
from training.data import add_day_ahead_features, load_weeks_dataframe


class TestDayAheadPhase2(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        data_dir = ML_ROOT.parent / "data"
        cls.weekly_dir = data_dir / "weekly"
        cls.zones_csv = data_dir / "zones.csv"
        cls.full_df, cls.zones_meta, _ = load_weeks_dataframe(
            cls.weekly_dir,
            cls.zones_csv,
            week_labels=["2026-W41", "2026-W42"],
            closed_only=True,
        )

    def test_no_lag_1_to_4_in_day_ahead_features(self) -> None:
        for forbidden in ("lag_1", "lag_2", "lag_3", "lag_4", "demand_velocity", "demand_accel"):
            self.assertNotIn(forbidden, FEATURE_COLUMNS)

    def test_training_vs_serving_day_ahead_parity(self) -> None:
        train_raw = self.full_df[self.full_df["week"] == "2026-W41"].copy()
        val_raw = self.full_df[self.full_df["week"] == "2026-W42"].copy()
        target_date = "2026-10-13"  # Tuesday of W42 (has both D=2026-10-12 and D-6=2026-10-06)

        store = SlotProfileStore.fit(train_raw, use_dow_features=True)
        clim = ClimatologyStore.fit(train_raw)

        day_t_raw = val_raw[val_raw["date_ist"] == target_date].copy()
        ctx_lt_t = self.full_df[self.full_df["date_ist"] < target_date].copy()

        feat_df = add_day_ahead_features(
            day_t_raw,
            ctx_lt_t,
            store,
            clim,
            use_dow_features=True,
            use_climatology_weather=True,
        )

        gh = "qp02zt"
        z_feat = feat_df[feat_df["geohash"] == gh].sort_values("slot_of_day")
        day_d_rows = ctx_lt_t[(ctx_lt_t["geohash"] == gh) & (ctx_lt_t["date_ist"] == "2026-10-12")].sort_values("slot_of_day")
        day_d6_rows = ctx_lt_t[(ctx_lt_t["geohash"] == gh) & (ctx_lt_t["date_ist"] == "2026-10-06")].sort_values("slot_of_day")

        srv_rows, fallbacks = build_serving_day_rows(
            geohash=gh,
            target_date_str=target_date,
            zone_meta=self.zones_meta[gh],
            slot_profile_store=store,
            climatology_store=clim,
            day_d_values=day_d_rows["demand"].tolist(),
            day_d_minus_6_values=day_d6_rows["demand"].tolist(),
            use_dow_features=True,
        )
        self.assertEqual(len(srv_rows), 96)
        self.assertIn("climatology_weather", fallbacks)
        self.assertNotIn("lag_24h", fallbacks)
        self.assertNotIn("lag_7d", fallbacks)

        train_mat = build_feature_matrix(z_feat, FEATURE_COLUMNS)
        srv_mat = np.array([[r[c] for c in FEATURE_COLUMNS] for r in srv_rows], dtype=np.float32)
        np.testing.assert_allclose(train_mat, srv_mat, rtol=1e-5, atol=1e-5)

    def test_zero_leakage_target_day_rows_ignored(self) -> None:
        train_raw = self.full_df[self.full_df["week"] == "2026-W41"].copy()
        target_date = "2026-10-13"
        day_t_raw = self.full_df[self.full_df["date_ist"] == target_date].copy()
        ctx_lt_t = self.full_df[self.full_df["date_ist"] < target_date].copy()

        # Poison target_date in a full context copy; ensure features for target_date do NOT change
        poisoned_ctx = self.full_df.copy()
        poisoned_ctx.loc[poisoned_ctx["date_ist"] >= target_date, "demand"] = 0.9999

        store = SlotProfileStore.fit(train_raw, use_dow_features=True)
        clim = ClimatologyStore.fit(train_raw)

        f_clean = add_day_ahead_features(day_t_raw, ctx_lt_t, store, clim, use_climatology_weather=True)
        f_poison = add_day_ahead_features(day_t_raw, poisoned_ctx, store, clim, use_climatology_weather=True)

        m_clean = build_feature_matrix(f_clean, FEATURE_COLUMNS)
        m_poison = build_feature_matrix(f_poison, FEATURE_COLUMNS)
        np.testing.assert_allclose(m_clean, m_poison, rtol=1e-7, atol=1e-7)

    def test_hourly_interval_and_confidence(self) -> None:
        rng = np.random.default_rng(42)
        residuals = rng.normal(0.0, 0.02, size=500)
        hours = np.repeat(np.arange(20), 25)
        q = fit_hour_interval_quantiles(residuals, hours)
        p10, p90, conf = compute_interval_and_confidence(0.5, 9, q)
        self.assertGreaterEqual(p10, MIN_DEMAND)
        self.assertLessEqual(p90, MAX_DEMAND)
        self.assertLessEqual(p10, p90)
        self.assertAlmostEqual(conf, round(1.0 - (p90 - p10), 4), places=4)


if __name__ == "__main__":
    unittest.main()
