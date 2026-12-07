"""Swappable model artifact & metadata storage (Local filesystem + MongoDB GridFS)."""

from __future__ import annotations

import json
import os
import pickle
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional


class ModelRegistryStorage(ABC):
    """Abstract storage interface for versioned model artifacts and current pointer."""

    @abstractmethod
    def save_version(
        self,
        version: str,
        bundle_bytes: bytes,
        manifest: dict[str, Any],
        metrics: dict[str, Any],
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    def load_version(self, version: str) -> tuple[dict[str, Any], dict[str, Any]]:
        raise NotImplementedError

    @abstractmethod
    def get_current_version(self) -> Optional[str]:
        raise NotImplementedError

    @abstractmethod
    def set_current_version(self, version: str) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def list_versions(self) -> list[dict[str, Any]]:
        raise NotImplementedError

    @abstractmethod
    def get_drift_status(self) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def set_drift_status(self, drift_status: dict[str, Any]) -> None:
        raise NotImplementedError

    def get_pipeline_status(self) -> dict[str, Any]:
        return {
            "last_daily_run_at": None,
            "last_weekly_run_at": None,
            "last_promotion": None,
        }

    def update_pipeline_status(self, patch: dict[str, Any]) -> dict[str, Any]:
        return {**self.get_pipeline_status(), **patch}

    def load_current(self) -> Optional[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]]:
        version = self.get_current_version()
        if not version:
            return None
        bundle, manifest = self.load_version(version)
        drift = self.get_drift_status()
        return bundle, manifest, drift


class LocalModelStorage(ModelRegistryStorage):
    """Filesystem implementation of ModelRegistryStorage for local dev & tests."""

    def __init__(self, root_dir: Path):
        self.root_dir = Path(root_dir)
        self.versions_dir = self.root_dir / "versions"
        self.pointer_path = self.root_dir / "current.json"
        self.drift_path = self.root_dir / "drift_status.json"
        self.pipeline_path = self.root_dir / "pipeline_status.json"
        self.versions_dir.mkdir(parents=True, exist_ok=True)

    def save_version(
        self,
        version: str,
        bundle_bytes: bytes,
        manifest: dict[str, Any],
        metrics: dict[str, Any],
    ) -> None:
        vdir = self.versions_dir / version
        vdir.mkdir(parents=True, exist_ok=True)
        (vdir / "model_bundle.pkl").write_bytes(bundle_bytes)
        (vdir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        (vdir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    def load_version(self, version: str) -> tuple[dict[str, Any], dict[str, Any]]:
        vdir = self.versions_dir / version
        bundle_path = vdir / "model_bundle.pkl"
        manifest_path = vdir / "manifest.json"
        if not bundle_path.exists():
            raise FileNotFoundError(f"Version '{version}' not found in {self.versions_dir}")
        bundle = pickle.loads(bundle_path.read_bytes())
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
        return bundle, manifest

    def get_current_version(self) -> Optional[str]:
        if not self.pointer_path.exists():
            return None
        data = json.loads(self.pointer_path.read_text(encoding="utf-8"))
        return data.get("version")

    def set_current_version(self, version: str) -> dict[str, Any]:
        if not (self.versions_dir / version / "model_bundle.pkl").exists():
            raise FileNotFoundError(f"Cannot promote unknown version '{version}'.")
        prev = self.get_current_version()
        payload = {
            "version": version,
            "previous_version": prev if prev != version else None,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        self.pointer_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload

    def list_versions(self) -> list[dict[str, Any]]:
        out = []
        for vdir in sorted(self.versions_dir.iterdir()):
            if not vdir.is_dir():
                continue
            mpath = vdir / "manifest.json"
            manifest = json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else {}
            out.append({
                "version": vdir.name,
                "created_at": manifest.get("created_at"),
                "labels": manifest.get("labels", []),
            })
        return out

    def get_drift_status(self) -> dict[str, Any]:
        if not self.drift_path.exists():
            return {"drift_detected": False, "consecutive_drift_days": 0}
        return json.loads(self.drift_path.read_text(encoding="utf-8"))

    def set_drift_status(self, drift_status: dict[str, Any]) -> None:
        self.drift_path.write_text(json.dumps(drift_status, indent=2), encoding="utf-8")

    def get_pipeline_status(self) -> dict[str, Any]:
        default = {
            "last_daily_run_at": None,
            "last_weekly_run_at": None,
            "last_promotion": None,
        }
        if not self.pipeline_path.exists():
            return default
        data = json.loads(self.pipeline_path.read_text(encoding="utf-8"))
        return {**default, **data}

    def update_pipeline_status(self, patch: dict[str, Any]) -> dict[str, Any]:
        merged = {**self.get_pipeline_status(), **patch}
        self.pipeline_path.write_text(json.dumps(merged, indent=2), encoding="utf-8")
        return merged


class GridFSModelStorage(ModelRegistryStorage):
    """MongoDB GridFS implementation for ephemeral Render web + cron workers."""

    def __init__(self, mongo_uri: str, db_name: str = "gridlock_predictions"):
        from gridfs import GridFSBucket
        from pymongo import MongoClient

        self.client = MongoClient(mongo_uri, serverSelectionTimeoutMS=10000)
        self.db = self.client[db_name]
        self.bucket = GridFSBucket(self.db, bucket_name="ml_models")
        self.versions_col = self.db["model_registry_versions"]
        self.state_col = self.db["model_registry_state"]

    def save_version(
        self,
        version: str,
        bundle_bytes: bytes,
        manifest: dict[str, Any],
        metrics: dict[str, Any],
    ) -> None:
        filename = f"{version}/model_bundle.pkl"
        # Replace any existing file with same filename for idempotency
        for existing in self.bucket.find({"filename": filename}):
            self.bucket.delete(existing._id)

        file_id = self.bucket.upload_from_stream(
            filename,
            bundle_bytes,
            metadata={"version": version, "uploaded_at": datetime.now(timezone.utc).isoformat()},
        )
        self.versions_col.update_one(
            {"version": version},
            {
                "$set": {
                    "version": version,
                    "gridfs_file_id": file_id,
                    "filename": filename,
                    "manifest": manifest,
                    "metrics": metrics,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                }
            },
            upsert=True,
        )

    def load_version(self, version: str) -> tuple[dict[str, Any], dict[str, Any]]:
        doc = self.versions_col.find_one({"version": version})
        if not doc:
            raise FileNotFoundError(f"Model version '{version}' not found in GridFS registry.")
        stream = self.bucket.open_download_stream(doc["gridfs_file_id"])
        bundle = pickle.loads(stream.read())
        return bundle, doc.get("manifest", {})

    def get_current_version(self) -> Optional[str]:
        doc = self.state_col.find_one({"_id": "current"})
        return doc.get("version") if doc else None

    def set_current_version(self, version: str) -> dict[str, Any]:
        doc = self.versions_col.find_one({"version": version})
        if not doc:
            raise FileNotFoundError(f"Cannot promote unknown version '{version}'.")
        prev = self.get_current_version()
        payload = {
            "version": version,
            "previous_version": prev if prev != version else None,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        self.state_col.update_one({"_id": "current"}, {"$set": payload}, upsert=True)
        return payload

    def list_versions(self) -> list[dict[str, Any]]:
        cursor = self.versions_col.find(
            {}, {"_id": 0, "version": 1, "manifest.created_at": 1, "manifest.labels": 1}
        ).sort("version", 1)
        return [
            {
                "version": d["version"],
                "created_at": d.get("manifest", {}).get("created_at"),
                "labels": d.get("manifest", {}).get("labels", []),
            }
            for d in cursor
        ]

    def get_drift_status(self) -> dict[str, Any]:
        doc = self.state_col.find_one({"_id": "drift"}, {"_id": 0})
        return doc or {"drift_detected": False, "consecutive_drift_days": 0}

    def set_drift_status(self, drift_status: dict[str, Any]) -> None:
        self.state_col.update_one({"_id": "drift"}, {"$set": drift_status}, upsert=True)

    def get_pipeline_status(self) -> dict[str, Any]:
        default = {
            "last_daily_run_at": None,
            "last_weekly_run_at": None,
            "last_promotion": None,
        }
        doc = self.state_col.find_one({"_id": "pipeline"}, {"_id": 0})
        return {**default, **(doc or {})}

    def update_pipeline_status(self, patch: dict[str, Any]) -> dict[str, Any]:
        merged = {**self.get_pipeline_status(), **patch}
        self.state_col.update_one({"_id": "pipeline"}, {"$set": merged}, upsert=True)
        return merged


def build_storage_from_env() -> ModelRegistryStorage:
    mongo_uri = os.environ.get("MONGODB_URI", "").strip()
    prefer_local = os.environ.get("MODEL_REGISTRY_LOCAL", "false").lower() == "true"
    if mongo_uri and not prefer_local:
        db_name = os.environ.get("MONGO_DB", "gridlock_predictions")
        return GridFSModelStorage(mongo_uri, db_name=db_name)

    ml_root = Path(__file__).resolve().parents[1]
    registry_dir = Path(os.environ.get("LOCAL_REGISTRY_DIR", str(ml_root / "artifacts" / "registry")))
    return LocalModelStorage(registry_dir)
