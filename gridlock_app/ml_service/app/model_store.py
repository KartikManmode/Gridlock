"""Model artifact & metadata loader (GridFS registry, local registry, or local artifact dir)."""

from __future__ import annotations

import json
import os
import pickle
from pathlib import Path
from typing import Any

from app.inference import ModelPredictor


def load_predictor_from_local(
    artifact_dir: Path,
) -> tuple[ModelPredictor, dict[str, Any], dict[str, Any]]:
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

    pipeline_path = artifact_dir / "pipeline_status.json"
    pipeline_status = (
        json.loads(pipeline_path.read_text(encoding="utf-8"))
        if pipeline_path.exists()
        else {
            "last_daily_run_at": None,
            "last_weekly_run_at": None,
            "last_promotion": None,
        }
    )
    return ModelPredictor(bundle, manifest), drift_status, pipeline_status


def load_current_predictor() -> tuple[ModelPredictor, dict[str, Any], dict[str, Any]]:
    """Load active model from registry storage or explicit local directory.

    Never falls back silently when registry is empty or unreachable.
    """
    ml_root = Path(__file__).resolve().parents[1]
    default_dir = ml_root / "artifacts" / "local_current"
    artifact_dir = Path(os.environ.get("MODEL_ARTIFACT_DIR", str(default_dir)))
    prefer_local_dir = os.environ.get("MODEL_SOURCE_LOCAL", "false").lower() == "true"

    if prefer_local_dir:
        return load_predictor_from_local(artifact_dir)

    from registry.storage import build_storage_from_env

    storage = build_storage_from_env()
    try:
        current = storage.load_current()
        if current is None:
            raise RuntimeError(
                "Model registry has no 'current' model version promoted yet."
            )
        bundle, manifest, drift_status = current
        pipeline_status = storage.get_pipeline_status()
        return ModelPredictor(bundle, manifest), drift_status, pipeline_status
    finally:
        if hasattr(storage, "client"):
            try:
                storage.client.close()
            except Exception:
                pass
