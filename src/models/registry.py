"""Model artifact persistence and version metadata."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

import joblib


@dataclass
class ModelMetadata:
    """Canonical metadata stored alongside persisted churn model artifacts."""

    model_name: str
    model_type: str
    roc_auc: float
    pr_auc: float
    f1: float
    brier_score: float
    feature_names: list[str]
    threshold: float = 0.50
    version: str = "1.0.0"
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize metadata to a JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ModelMetadata:
        """Reconstruct ModelMetadata from a JSON dictionary."""
        known = {
            "model_name",
            "model_type",
            "roc_auc",
            "pr_auc",
            "f1",
            "brier_score",
            "feature_names",
            "threshold",
            "version",
            "created_at",
            "extra",
        }
        extra = dict(payload.get("extra", {}))
        for key, value in payload.items():
            if key not in known:
                extra[key] = value
        return cls(
            model_name=str(payload["model_name"]),
            model_type=str(payload["model_type"]),
            roc_auc=float(payload["roc_auc"]),
            pr_auc=float(payload["pr_auc"]),
            f1=float(payload["f1"]),
            brier_score=float(payload["brier_score"]),
            feature_names=[str(c) for c in payload["feature_names"]],
            threshold=float(payload.get("threshold", 0.50)),
            version=str(payload.get("version", "1.0.0")),
            created_at=str(payload.get("created_at", datetime.now(timezone.utc).isoformat())),
            extra=extra,
        )


def _sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def save_model_artifact(
    model: Any,
    model_dir: Path,
    name: str,
    metadata: ModelMetadata | dict[str, Any] | None = None,
) -> Path:
    """Persist a model artifact with joblib and optional JSON metadata + SHA-256 digest."""
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = model_dir / f"{name}.joblib"
    joblib.dump(model, artifact_path)
    digest = _sha256_file(artifact_path)
    if metadata is not None:
        meta_dict = metadata.to_dict() if isinstance(metadata, ModelMetadata) else dict(metadata)
        meta_dict["artifact_sha256"] = digest
        (model_dir / f"{name}.meta.json").write_text(
            json.dumps(meta_dict, indent=2), encoding="utf-8"
        )
    return artifact_path


def load_model_artifact(model_dir: Path, name: str) -> Any:
    """Load a persisted model artifact after verifying SHA-256 integrity if recorded."""
    model_dir = Path(model_dir)
    artifact_path = model_dir / f"{name}.joblib"
    if not artifact_path.exists():
        raise FileNotFoundError(f"Model artifact not found: {artifact_path}")
    meta_path = model_dir / f"{name}.meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        expected_sha = meta.get("artifact_sha256")
        if expected_sha and _sha256_file(artifact_path) != expected_sha:
            raise ValueError(f"Artifact integrity check failed for {artifact_path}")
    return joblib.load(artifact_path)


def load_model_metadata(model_dir: Path, name: str) -> dict[str, Any]:
    """Load JSON metadata associated with a persisted model artifact."""
    meta_path = Path(model_dir) / f"{name}.meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Model metadata not found: {meta_path}")
    return json.loads(meta_path.read_text(encoding="utf-8"))


def load_model_bundle(model_dir: Path, name: str) -> tuple[Any, dict[str, Any]]:
    """Load both the joblib model artifact and its metadata dictionary."""
    model = load_model_artifact(model_dir, name)
    meta_path = Path(model_dir) / f"{name}.meta.json"
    metadata = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    return model, metadata


def list_model_artifacts(model_dir: Path) -> list[str]:
    """Return sorted names of persisted model artifacts in model_dir."""
    model_dir = Path(model_dir)
    if not model_dir.exists():
        return []
    return sorted(p.stem for p in model_dir.glob("*.joblib"))
