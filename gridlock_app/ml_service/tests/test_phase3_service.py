"""Unit tests for v3 Day-Ahead FastAPI ML service endpoints, auth, and empty-start guards."""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

os.environ.setdefault("MODEL_SOURCE_LOCAL", "true")

from app.main import app, reload_model_state, state


class TestPhase3FastAPIService(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        os.environ["ML_INTERNAL_KEY"] = "test-internal-key"
        os.environ["MODEL_SOURCE_LOCAL"] = "true"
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

    def test_no_empty_start_raises_on_empty_registry(self) -> None:
        tmp = Path(tempfile.mkdtemp())
        old_local = os.environ.get("MODEL_SOURCE_LOCAL")
        old_reg = os.environ.get("MODEL_REGISTRY_LOCAL")
        old_dir = os.environ.get("LOCAL_REGISTRY_DIR")
        old_mongo = os.environ.get("MONGODB_URI")
        try:
            os.environ["MODEL_SOURCE_LOCAL"] = "false"
            os.environ["MODEL_REGISTRY_LOCAL"] = "true"
            os.environ["LOCAL_REGISTRY_DIR"] = str(tmp)
            os.environ["MONGODB_URI"] = ""
            with self.assertRaises(RuntimeError):
                reload_model_state()
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
            if old_local is None:
                os.environ.pop("MODEL_SOURCE_LOCAL", None)
            else:
                os.environ["MODEL_SOURCE_LOCAL"] = old_local
            if old_reg is None:
                os.environ.pop("MODEL_REGISTRY_LOCAL", None)
            else:
                os.environ["MODEL_REGISTRY_LOCAL"] = old_reg
            if old_dir is None:
                os.environ.pop("LOCAL_REGISTRY_DIR", None)
            else:
                os.environ["LOCAL_REGISTRY_DIR"] = old_dir
            if old_mongo is None:
                os.environ.pop("MONGODB_URI", None)
            else:
                os.environ["MONGODB_URI"] = old_mongo
            reload_model_state()

    def test_internal_key_required_and_model_info_fields(self) -> None:
        res = self.client.get("/model/info")
        self.assertEqual(res.status_code, 403)

        ok = self.client.get("/model/info", headers={"X-Internal-Key": "test-internal-key"})
        self.assertEqual(ok.status_code, 200)
        info = ok.json()
        self.assertEqual(info["model_version"], "model_2026-W48")
        self.assertTrue(info["synthetic_only"])
        self.assertIn("provisional", info)
        self.assertIn("stale_pipeline_warning", info)
        self.assertIn("last_daily_run_at", info)
        self.assertIn("zone_dow_slot_mean", info["metrics_summary"])

    def test_legacy_v2_routes_removed(self) -> None:
        r1 = self.client.post("/predict", json={})
        r2 = self.client.post("/rollout", json={})
        self.assertEqual(r1.status_code, 404)
        self.assertEqual(r2.status_code, 404)

    def test_forecast_day_missing_inputs_reports_fallback_features(self) -> None:
        res = self.client.post(
            "/forecast/day",
            headers={"X-Internal-Key": "test-internal-key"},
            json={
                "target_date": "2026-12-01",
                "zones": [
                    {
                        "geohash": "qp02zt",
                        "day_d_values": [],
                        "day_d_minus_6_values": [],
                    },
                    {
                        "zone_id": 2,
                        "day_d_values": [0.35] * 96,
                        "day_d_minus_6_values": [0.32] * 96,
                        "weather": "Rain",
                        "temperature": 23.0,
                    },
                ],
            },
        )
        self.assertEqual(res.status_code, 200, res.text)
        data = res.json()
        self.assertEqual(data["model_source"], "trained")
        self.assertEqual(data["target_date"], "2026-12-01")
        self.assertEqual(len(data["results"]), 2)
        self.assertEqual(len(data["results"][0]["points"]), 96)
        self.assertIn("lag_24h", data["results"][0]["fallback_features_used"])
        self.assertIn("lag_7d", data["results"][0]["fallback_features_used"])
        self.assertIn("climatology_weather", data["results"][0]["fallback_features_used"])
        self.assertEqual(data["results"][1]["fallback_features_used"], [])
        for pt in data["results"][0]["points"]:
            self.assertGreaterEqual(pt["predicted"], 0.02)
            self.assertLessEqual(pt["predicted"], 1.0)
            self.assertLessEqual(pt["p10"], pt["p90"])

    def test_whatif_weather_override_changes_forecast(self) -> None:
        base_zone = {
            "zone_id": 6,
            "day_d_values": [0.50] * 96,
            "day_d_minus_6_values": [0.50] * 96,
        }
        sunny = self.client.post(
            "/forecast/day",
            headers={"X-Internal-Key": "test-internal-key"},
            json={"target_date": "2026-12-01", "zones": [{**base_zone, "weather": "Sunny", "temperature": 32.0}]},
        )
        rainy = self.client.post(
            "/forecast/day",
            headers={"X-Internal-Key": "test-internal-key"},
            json={"target_date": "2026-12-01", "zones": [{**base_zone, "weather": "Rain", "temperature": 22.0}]},
        )
        self.assertEqual(sunny.status_code, 200)
        self.assertEqual(rainy.status_code, 200)
        s_pts = [p["predicted"] for p in sunny.json()["results"][0]["points"]]
        r_pts = [p["predicted"] for p in rainy.json()["results"][0]["points"]]
        max_diff = max(abs(a - b) for a, b in zip(s_pts, r_pts))
        self.assertGreater(max_diff, 0.005)

    def test_admin_reload(self) -> None:
        res = self.client.post(
            "/admin/reload",
            headers={"X-Internal-Key": "test-internal-key"},
        )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["status"], "reloaded")
        self.assertEqual(res.json()["model_version"], "model_2026-W48")


if __name__ == "__main__":
    unittest.main()
