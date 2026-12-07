"""Security regression tests for ModelRegistry path confinement and integrity checks."""

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pytest
from sklearn.linear_model import Ridge

from src.mlops.registry import ModelRegistry


def _fit_dummy_model() -> Ridge:
    model = Ridge(alpha=1.0)
    model.fit(np.array([[1.0, 2.0], [3.0, 4.0]]), np.array([10.0, 20.0]))
    return model


def _rewrite_index(registry: ModelRegistry, mutator) -> None:
    index = json.loads(registry.registry_index_file.read_text(encoding="utf-8"))
    mutator(index)
    registry.registry_index_file.write_text(json.dumps(index, indent=2), encoding="utf-8")


def _fail_if_deserialized(*args, **kwargs):
    raise AssertionError("joblib.load must not be called for rejected artifacts")


def test_register_and_load_records_and_verifies_sha256(tmp_path: Path):
    registry = ModelRegistry(tmp_path / "models")
    model = _fit_dummy_model()

    artifact_path = registry.register_model(
        model_object=model,
        series_id="Salmon__export_vlu__World",
        commodity_desc="Salmon",
        target_metric="export_vlu",
        champion_model_name="RidgeRegression",
        metrics={"mae": 0.5},
        version="v1.0.0",
    )

    expected_digest = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
    loaded_model, meta = registry.load_model("Salmon__export_vlu__World", version="v1.0.0")

    assert meta["sha256"] == expected_digest
    sidecar_meta = json.loads(artifact_path.with_suffix(".json").read_text(encoding="utf-8"))
    assert sidecar_meta["sha256"] == expected_digest
    assert loaded_model.predict(np.array([[1.0, 2.0]]))[0] == pytest.approx(
        model.predict(np.array([[1.0, 2.0]]))[0]
    )


def test_load_rejects_dotdot_path_traversal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    models_dir = tmp_path / "models"
    registry = ModelRegistry(models_dir)
    registry.register_model(
        model_object={"ok": True},
        series_id="fish",
        commodity_desc="fish",
        target_metric="export_vlu",
        champion_model_name="Naive",
        metrics={"mae": 0.0},
        version="v1",
    )

    outside_artifact = tmp_path / "outside.joblib"
    joblib.dump({"evil": True}, outside_artifact)
    outside_sha = hashlib.sha256(outside_artifact.read_bytes()).hexdigest()

    def mutate(index):
        entry = index["fish"]["versions"]["v1"]
        entry["artifact_path"] = "../outside.joblib"
        entry["sha256"] = outside_sha

    _rewrite_index(registry, mutate)
    monkeypatch.setattr(joblib, "load", _fail_if_deserialized)

    with pytest.raises(ValueError, match="outside models directory"):
        registry.load_model("fish", version="v1")


def test_load_rejects_absolute_path_outside_models_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    models_dir = tmp_path / "models"
    registry = ModelRegistry(models_dir)
    registry.register_model(
        model_object={"ok": True},
        series_id="fish",
        commodity_desc="fish",
        target_metric="export_vlu",
        champion_model_name="Naive",
        metrics={"mae": 0.0},
        version="v1",
    )

    outside_artifact = tmp_path / "absolute_outside.joblib"
    joblib.dump({"evil": True}, outside_artifact)
    outside_sha = hashlib.sha256(outside_artifact.read_bytes()).hexdigest()

    def mutate(index):
        entry = index["fish"]["versions"]["v1"]
        entry["artifact_path"] = str(outside_artifact.resolve())
        entry["sha256"] = outside_sha

    _rewrite_index(registry, mutate)
    monkeypatch.setattr(joblib, "load", _fail_if_deserialized)

    with pytest.raises(ValueError, match="outside models directory"):
        registry.load_model("fish", version="v1")


def test_load_rejects_symlink_escape(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    models_dir = tmp_path / "models"
    registry = ModelRegistry(models_dir)
    registry.register_model(
        model_object={"ok": True},
        series_id="fish",
        commodity_desc="fish",
        target_metric="export_vlu",
        champion_model_name="Naive",
        metrics={"mae": 0.0},
        version="v1",
    )

    outside_artifact = tmp_path / "escaped.joblib"
    joblib.dump({"evil": True}, outside_artifact)
    outside_sha = hashlib.sha256(outside_artifact.read_bytes()).hexdigest()

    symlink_path = models_dir / "symlinked_model.joblib"
    symlink_path.symlink_to(outside_artifact)

    def mutate(index):
        entry = index["fish"]["versions"]["v1"]
        entry["artifact_path"] = symlink_path.name
        entry["sha256"] = outside_sha

    _rewrite_index(registry, mutate)
    monkeypatch.setattr(joblib, "load", _fail_if_deserialized)

    with pytest.raises(ValueError, match="outside models directory"):
        registry.load_model("fish", version="v1")


def test_load_rejects_internal_symlink(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    models_dir = tmp_path / "models"
    registry = ModelRegistry(models_dir)
    artifact_path = registry.register_model(
        model_object={"ok": True},
        series_id="fish",
        commodity_desc="fish",
        target_metric="export_vlu",
        champion_model_name="Naive",
        metrics={"mae": 0.0},
        version="v1",
    )

    internal_link = models_dir / "alias.joblib"
    internal_link.symlink_to(artifact_path)

    def mutate(index):
        index["fish"]["versions"]["v1"]["artifact_path"] = internal_link.name

    _rewrite_index(registry, mutate)
    monkeypatch.setattr(joblib, "load", _fail_if_deserialized)

    with pytest.raises(ValueError, match="symlinked"):
        registry.load_model("fish", version="v1")


def test_load_rejects_tampered_artifact_sha256_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    registry = ModelRegistry(tmp_path / "models")
    artifact_path = registry.register_model(
        model_object={"ok": True},
        series_id="fish",
        commodity_desc="fish",
        target_metric="export_vlu",
        champion_model_name="Naive",
        metrics={"mae": 0.0},
        version="v1",
    )

    # Tamper with persisted artifact bytes without updating metadata digest
    artifact_path.write_bytes(artifact_path.read_bytes() + b"tampered")
    monkeypatch.setattr(joblib, "load", _fail_if_deserialized)

    with pytest.raises(ValueError, match="SHA-256 checksum mismatch"):
        registry.load_model("fish", version="v1")


@pytest.mark.parametrize("bad_digest", [None, "", "not-a-sha256", "a" * 63, "z" * 64])
def test_load_rejects_missing_or_malformed_sha256(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_digest
):
    registry = ModelRegistry(tmp_path / "models")
    registry.register_model(
        model_object={"ok": True},
        series_id="fish",
        commodity_desc="fish",
        target_metric="export_vlu",
        champion_model_name="Naive",
        metrics={"mae": 0.0},
        version="v1",
    )

    def mutate(index):
        entry = index["fish"]["versions"]["v1"]
        if bad_digest is None:
            entry.pop("sha256", None)
        else:
            entry["sha256"] = bad_digest

    _rewrite_index(registry, mutate)
    monkeypatch.setattr(joblib, "load", _fail_if_deserialized)

    with pytest.raises(ValueError, match="Missing or invalid SHA-256 digest"):
        registry.load_model("fish", version="v1")


def test_load_missing_artifact_inside_models_dir_raises_file_not_found(tmp_path: Path):
    registry = ModelRegistry(tmp_path / "models")
    artifact_path = registry.register_model(
        model_object={"ok": True},
        series_id="fish",
        commodity_desc="fish",
        target_metric="export_vlu",
        champion_model_name="Naive",
        metrics={"mae": 0.0},
        version="v1",
    )
    artifact_path.unlink()

    with pytest.raises(FileNotFoundError, match="Model artifact file missing"):
        registry.load_model("fish", version="v1")
