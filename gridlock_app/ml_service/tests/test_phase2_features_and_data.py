"""Unit tests for Phase 2 feature parity, IST/UTC boundaries, and lag causality."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from app.blend import (
    compute_interval_and_confidence,
    fit_interval_quantiles,
)
from app.features import (
    FEATURE_COLUMNS,
    MAX_DEMAND,
    MIN_DEMAND,
    SlotProfileStore,
    build_feature_matrix,
    build_serving_feature_row,
    extract_neural_seq_array,
    load_zones_metadata,
)
from training.data import add_time_and_lag_features, get_closed_weeks, load_weeks_dataframe


class TestPhase2FeaturesAndData(unittest.TestCase):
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

    def test_training_vs_serving_feature_parity(self) -> None:
        train_raw = self.full_df[self.full_df["week"] == "2026-W41"].copy()
        val_raw = self.full_df[self.full_df["week"] == "2026-W42"].copy()

        store = SlotProfileStore.fit(train_raw, use_dow_features=True)
        val_feat = add_time_and_lag_features(
            val_raw, self.full_df, store, use_dow_features=True
        )

        # Check several rows including midnight boundary and weekend
        sample_indices = [0, 21, 96 * 21, len(val_feat) - 1]
        lookup = dict(
            zip(
                zip(self.full_df["geohash"].astype(str), self.full_df["slot_idx"].astype(int)),
                self.full_df["demand"].astype(float),
            )
        )

        for idx in sample_indices:
            row = val_feat.iloc[idx]
            gh = str(row["geohash"])
            s_idx = int(row["slot_idx"])
            lags = [lookup.get((gh, s_idx - k)) for k in (1, 2, 3, 4)]
            l24 = lookup.get((gh, s_idx - 96))
            l7d = lookup.get((gh, s_idx - 672))

            srv_dict, fallbacks = build_serving_feature_row(
                geohash=gh,
                target_ts=str(row["ts"]),
                zone_meta=self.zones_meta[gh],
                slot_profile_store=store,
                lags_15m=lags,
                lag_24h=l24,
                lag_7d=l7d,
                temperature=float(row["temperature"]),
                weather=str(row["weather"]),
                use_dow_features=True,
            )
            self.assertEqual(fallbacks, [])
            train_vec = build_feature_matrix(val_feat.iloc[[idx]], FEATURE_COLUMNS)[0]
            srv_vec = np.array([srv_dict[c] for c in FEATURE_COLUMNS], dtype=np.float32)
            np.testing.assert_allclose(train_vec, srv_vec, rtol=1e-5, atol=1e-5)

    def test_ist_utc_boundary_and_dow_disable(self) -> None:
        _, _ = load_zones_metadata(self.zones_csv)
        store = SlotProfileStore.fit(self.full_df, use_dow_features=False)
        gh = "qp02zt"
        # 2026-11-29T18:30:00Z is Monday 2026-11-30T00:00:00+05:30 IST
        srv_row, _ = build_serving_feature_row(
            geohash=gh,
            target_ts="2026-11-29T18:30:00Z",
            zone_meta=self.zones_meta[gh],
            slot_profile_store=store,
            lags_15m=[0.2, 0.2, 0.2, 0.2],
            lag_24h=0.2,
            lag_7d=0.2,
            use_dow_features=False,
        )
        self.assertEqual(srv_row["dow_sin"], 0.0)
        self.assertEqual(srv_row["dow_cos"], 0.0)
        self.assertEqual(srv_row["is_weekend"], 0.0)
        self.assertEqual(srv_row["is_holiday"], 0.0)
        # Hour 00:00 IST -> hour_sin = 0, hour_cos = 1
        self.assertAlmostEqual(srv_row["hour_sin"], 0.0, places=5)
        self.assertAlmostEqual(srv_row["hour_cos"], 1.0, places=5)

    def test_neural_seq_midnight_wrap(self) -> None:
        train_raw = self.full_df[self.full_df["week"] == "2026-W41"].copy()
        store = SlotProfileStore.fit(train_raw, use_dow_features=True)
        feat_df = add_time_and_lag_features(
            train_raw.iloc[:21], train_raw, store, use_dow_features=True
        )
        seq = extract_neural_seq_array(feat_df)
        self.assertEqual(seq.shape, (21, 20))
        # At 00:00 IST, lag_1 (indices 15..19) is 23:45 IST -> hour=23
        expected_h23_sin = np.sin(2.0 * np.pi * 23.0 / 24.0)
        self.assertAlmostEqual(float(seq[0, 16]), float(expected_h23_sin), places=5)

    def test_prediction_interval_and_confidence(self) -> None:
        quantiles = fit_interval_quantiles({"1": np.array([-0.03, -0.02, 0.01, 0.02])})
        p10, p90, conf = compute_interval_and_confidence(0.5, 1, quantiles)
        self.assertGreaterEqual(p10, MIN_DEMAND)
        self.assertLessEqual(p90, MAX_DEMAND)
        self.assertLessEqual(p10, p90)
        self.assertAlmostEqual(conf, round(1.0 - (p90 - p10), 4), places=4)

    def test_closed_weeks_chronological_order(self) -> None:
        closed = get_closed_weeks(self.weekly_dir)
        labels = [w["week"] for w in closed]
        self.assertEqual(labels, sorted(labels))
        self.assertEqual(len(labels), 8)


if __name__ == "__main__":
    unittest.main()
