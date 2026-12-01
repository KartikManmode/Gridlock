"""Model artifact & metadata loader (local directory or MongoDB GridFS registry)."""

from __future__ import annotations

import json
import os
import pickle
from pathlib import Path
from typing import Any

from app.inference import ModelPredictor


def load_predictor_from_local(artifact_dir: Path) -> tuple[ModelPredictor, dict[str, Any]]:
    bundle_path = artifact_dir / "model_bundle.pkl"
    manifest_path = artifact_dir / "manifest.json"
    if not bundle_path.exists():
        raise FileNotFoundError(f"Model bundle not found at {bundle_path}")

    with bundle_path.open("rb") as f:
        bundle = pickle.load(f)

    manifest: dict[str, Any] = {}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    drift_path = artifact_dir / "drift_status.json"
    drift_status = (
        json.loads(drift_path.read_text(encoding="utf-8"))
        if drift_path.exists()
        else {"drift_detected": False, "consecutive_drift_days": 0}
    )
    return ModelPredictor(bundle, manifest), drift_status


def load_current_predictor() -> tuple[ModelPredictor, dict[str, Any]]:
    """Load active model from GridFS registry (if configured) or local artifact dir."""
    ml_root = Path(__file__).resolve().parents[1]
    default_dir = ml_root / "artifacts" / "local_current"
    artifact_dir = Path(os.environ.get("MODEL_ARTIFACT_DIR", str(default_dir)))
    mongo_uri = os.environ.get("MONGODB_URI", "").strip()
    prefer_local = os.environ.get("MODEL_SOURCE_LOCAL", "false").lower() == "true"

    if mongo_uri and not prefer_local:
        try:
            from registry.storage import build_storage_from_env

            storage = build_storage_from_env()
            current = storage.load_current()
            if current is not None:
                bundle, manifest, drift_status = current
                return ModelPredictor(bundle, manifest), drift_status
        except Exception as err:
            print(f"[ModelStore] GridFS load failed ({err}); falling back to local artifacts.")

    return load_predictor_from_local(artifact_dir)
