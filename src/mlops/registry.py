"""Model Registry for versioning, saving, loading, and tracking model artifacts."""

import hashlib
import hmac
import io
import json
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import sklearn

from src.mlops.storage import write_json

_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")


class ModelRegistry:
    """Handles serialization, versioning, and metadata indexing for trained ML models."""

    def __init__(self, models_dir: Path):
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.registry_index_file = self.models_dir / "registry_index.json"

    @staticmethod
    def _extract_feature_columns(
        model_object: Any, feature_columns: Optional[List[str]] = None
    ) -> List[str]:
        """Resolves explicit feature columns or inspects fitted estimator metadata."""
        if feature_columns is not None:
            return [str(col) for col in feature_columns]
        fitted = getattr(model_object, "feature_names_in_", None)
        if fitted is not None:
            return [str(col) for col in fitted]
        return []

    @staticmethod
    def _compute_sha256(path: Path) -> str:
        """Compute the lowercase hexadecimal SHA-256 digest of a file."""
        hasher = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(65536), b""):
                hasher.update(chunk)
        return hasher.hexdigest()

    def _resolve_artifact_path(self, raw_artifact_path: Any) -> Path:
        """Resolve an artifact path and ensure canonical confinement inside models_dir."""
        if not isinstance(raw_artifact_path, str) or not raw_artifact_path.strip():
            raise ValueError("Model metadata is missing a valid artifact_path.")

        raw_path = Path(raw_artifact_path)
        candidate = raw_path if raw_path.is_absolute() else self.models_dir / raw_path
        models_root = self.models_dir.resolve()
        resolved = candidate.resolve()

        if not resolved.is_relative_to(models_root) or resolved == models_root:
            raise ValueError(
                f"Refusing to access artifact outside models directory: '{raw_artifact_path}'"
            )

        if candidate.is_symlink():
            raise ValueError(f"Refusing to access symlinked model artifact: '{raw_artifact_path}'")

        return resolved

    def register_model(
        self,
        model_object: Any,
        series_id: str,
        commodity_desc: str,
        target_metric: str,
        champion_model_name: str,
        metrics: Dict[str, float],
        version: Optional[str] = None,
        feature_columns: Optional[List[str]] = None,
        sklearn_version: Optional[str] = None,
    ) -> Path:
        """Saves a model artifact and updates the registry index with portable metadata."""
        version = version or f"run-{uuid.uuid4().hex}"
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", version) or version in {".", ".."}:
            raise ValueError("Invalid model version.")
        index = self._load_index()
        if version in index.get(series_id, {}).get("versions", {}):
            raise ValueError("Model version already registered; refusing overwrite.")
        clean_series_id = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in series_id)
        clean_series_id = (
            clean_series_id[:100] + "_" + hashlib.sha256(series_id.encode()).hexdigest()[:12]
        )
        artifact_filename = f"model_{clean_series_id}_{version}.joblib"
        artifact_path = self._resolve_artifact_path(artifact_filename)

        # Save model using joblib and compute integrity digest
        joblib.dump(model_object, artifact_path)
        artifact_sha256 = self._compute_sha256(artifact_path)

        resolved_features = self._extract_feature_columns(model_object, feature_columns)

        # Build metadata payload using portable relative artifact path
        metadata = {
            "series_id": series_id,
            "commodity_desc": commodity_desc,
            "target_metric": target_metric,
            "champion_model_name": champion_model_name,
            "version": version,
            "artifact_path": Path(artifact_filename).as_posix(),
            "sha256": artifact_sha256,
            "metrics": metrics,
            "feature_columns": resolved_features,
            "sklearn_version": sklearn_version or sklearn.__version__,
            "registered_at": datetime.now().isoformat(),
        }

        # Save individual metadata JSON
        meta_path = self.models_dir / f"model_{clean_series_id}_{version}.json"
        write_json(meta_path, metadata)

        # Update global index
        self._update_index(series_id, metadata)
        return artifact_path

    def load_model(
        self, series_id: str, version: Optional[str] = None
    ) -> Tuple[Any, Dict[str, Any]]:
        """Loads a model artifact and its metadata by series_id after integrity verification."""
        index = self._load_index()
        if series_id not in index:
            raise KeyError(f"No model registered for series_id: '{series_id}'")

        series_entry = index[series_id]
        target_version = version or series_entry.get("latest_version")
        if not target_version or target_version not in series_entry.get("versions", {}):
            raise KeyError(f"Version '{target_version}' not found for series_id '{series_id}'")

        meta = series_entry["versions"][target_version]
        artifact_path = self._resolve_artifact_path(meta.get("artifact_path"))
        if not artifact_path.exists():
            raise FileNotFoundError(f"Model artifact file missing: {artifact_path}")
        if not artifact_path.is_file():
            raise ValueError(f"Model artifact path is not a regular file: {artifact_path}")

        expected_sha256 = meta.get("sha256")
        if not isinstance(expected_sha256, str) or not _SHA256_HEX_RE.fullmatch(expected_sha256):
            raise ValueError(
                f"Missing or invalid SHA-256 digest in metadata for '{series_id}' "
                f"version '{target_version}'."
            )

        payload = artifact_path.read_bytes()
        actual_sha256 = hashlib.sha256(payload).hexdigest()
        if not hmac.compare_digest(actual_sha256, expected_sha256.lower()):
            raise ValueError(
                f"SHA-256 checksum mismatch for model artifact '{artifact_path.name}'; "
                "refusing to deserialize potentially tampered artifact."
            )

        model_obj = joblib.load(io.BytesIO(payload))
        return model_obj, meta

    def list_models(self) -> Dict[str, Any]:
        """Returns the full registry index."""
        return self._load_index()

    def _load_index(self) -> Dict[str, Any]:
        if self.registry_index_file.exists():
            return json.loads(self.registry_index_file.read_text(encoding="utf-8"))
        return {}

    def _update_index(self, series_id: str, metadata: Dict[str, Any]) -> None:
        index = self._load_index()
        version = metadata["version"]

        if series_id not in index:
            index[series_id] = {
                "series_id": series_id,
                "commodity_desc": metadata["commodity_desc"],
                "target_metric": metadata["target_metric"],
                "latest_version": version,
                "versions": {},
            }

        index[series_id]["latest_version"] = version
        index[series_id]["versions"][version] = metadata

        write_json(self.registry_index_file, index)
