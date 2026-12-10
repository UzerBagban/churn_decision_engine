"""Model artifact persistence and version metadata."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import joblib


def save_model_artifact(model: Any, model_dir: Path, name: str, metadata: dict[str, Any] | None = None) -> Path:
    """Persist a model artifact with joblib and optional JSON metadata."""
    model_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = model_dir / f"{name}.joblib"
    joblib.dump(model, artifact_path)
    if metadata is not None:
        (model_dir / f"{name}.meta.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return artifact_path


def load_model_artifact(model_dir: Path, name: str) -> Any:
    """Load a persisted model artifact."""
    artifact_path = model_dir / f"{name}.joblib"
    if not artifact_path.exists():
        raise FileNotFoundError(f"Model artifact not found: {artifact_path}")
    return joblib.load(artifact_path)
