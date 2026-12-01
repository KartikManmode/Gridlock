"""Unit tests for Phase 3 FastAPI ML service endpoints, auth, and fallbacks."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from app.main import app, state


class TestPhase3FastAPIService(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        os.environ["ML_INTERNAL_KEY"] = "test-internal-key"
        cls.client = TestClient(app)
        cls.client.__enter__()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.client.__exit__(None, None, None)

    def test_health_and_unloaded_503(self) -> None:
        res = self.client.get("/health")
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertTrue(body["loaded"])
        self.assertEqual(body["model_version"], "model_2026-W48")

        saved_pred = state.predictor
        try:
            state.predictor = None
            res503 = self.client.get("/health")
            self.assertEqual(res503.status_code, 503)
        finally:
            state.predictor = saved_pred

    def test_internal_key_required(self) -> None:
        res = self.client.get("/model/info")
        self.assertEqual(res.status_code, 403)

        ok = self.client.get("/model/info", headers={"X-Internal-Key": "test-internal-key"})
        self.assertEqual(ok.status_code, 200)
        self.assertEqual(ok.json()["model_version"], "model_2026-W48")

    def test_predict_missing_lags_reports_fallback_features(self) -> None:
        res = self.client.post(
            "/predict",
            headers={"X-Internal-Key": "test-internal-key"},
            json={
                "geohash": "qp02zt",
                "as_of_ts": "2026-12-01T09:00:00+05:30",
                "horizon_slots": 1,
                "lags_15m": [0.5],
                "temperature": 25.0,
                "weather": "Sunny",
            },
        )
        self.assertEqual(res.status_code, 200, res.text)
        data = res.json()
        self.assertEqual(data["model_source"], "trained")
        self.assertGreaterEqual(data["predicted_demand"], 0.02)
        self.assertLessEqual(data["predicted_demand"], 1.0)
        self.assertLessEqual(data["p10"], data["p90"])
        self.assertIn("lag_24h", data["fallback_features_used"])
        self.assertIn("lag_7d", data["fallback_features_used"])

    def test_batch_and_rollout(self) -> None:
        batch = self.client.post(
            "/predict/batch",
            headers={"X-Internal-Key": "test-internal-key"},
            json={
                "items": [
                    {
                        "zone_id": 1,
                        "as_of_ts": "2026-12-01T09:00:00+05:30",
                        "horizon_slots": 1,
                        "lags_15m": [0.5, 0.48, 0.45, 0.42],
                        "lag_24h": 0.49,
                        "lag_7d": 0.51,
                    },
                    {
                        "zone_id": 2,
                        "as_of_ts": "2026-12-01T09:00:00+05:30",
                        "horizon_slots": 1,
                        "lags_15m": [0.4, 0.38, 0.36, 0.35],
                        "lag_24h": 0.41,
                        "lag_7d": 0.42,
                    },
                ]
            },
        )
        self.assertEqual(batch.status_code, 200)
        self.assertEqual(batch.json()["count"], 2)

        roll = self.client.post(
            "/rollout",
            headers={"X-Internal-Key": "test-internal-key"},
            json={
                "as_of_ts": "2026-12-01T09:00:00+05:30",
                "horizon_slots": 12,
                "zones": [{"zone_id": 1, "lags_15m": [0.5, 0.48, 0.45, 0.42]}],
            },
        )
        self.assertEqual(roll.status_code, 200)
        pts = roll.json()["results"][0]["points"]
        self.assertEqual(len(pts), 12)
        for pt in pts:
            self.assertGreaterEqual(pt["predicted_demand"], 0.02)
            self.assertLessEqual(pt["predicted_demand"], 1.0)

    def test_admin_reload(self) -> None:
        res = self.client.post(
            "/admin/reload",
            headers={"X-Internal-Key": "test-internal-key"},
        )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["status"], "reloaded")


if __name__ == "__main__":
    unittest.main()
