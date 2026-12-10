"""Real-time and batch churn scoring utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.models.registry import load_model_bundle


def classify_risk_tier(probability: float) -> str:
    """Map calibrated churn probability to a business risk tier."""
    if probability >= 0.70:
        return "critical"
    if probability >= 0.45:
        return "high"
    if probability >= 0.25:
        return "medium"
    return "low"


def predict_with_confidence(model: Any, features: np.ndarray | pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return churn probabilities and margin-based confidence scores in [0, 1]."""
    probs = np.asarray(model.predict_proba(features)[:, 1], dtype=float)
    confidence = np.abs(probs - 0.5) * 2.0
    return probs, confidence


class ChurnPredictor:
    """High-level wrapper for single-row and batch churn inference."""

    def __init__(
        self,
        model: Any,
        feature_names: list[str] | None = None,
        threshold: float = 0.50,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.model = model
        self.metadata = dict(metadata or {})
        self.feature_names = (
            list(feature_names)
            if feature_names is not None
            else [str(f) for f in self.metadata.get("feature_names", [])]
        )
        self.threshold = float(threshold if threshold is not None else self.metadata.get("threshold", 0.50))

    @classmethod
    def from_registry(cls, model_dir: Path, name: str) -> ChurnPredictor:
        """Instantiate a ChurnPredictor from a saved registry artifact and metadata."""
        model, metadata = load_model_bundle(model_dir=model_dir, name=name)
        return cls(
            model=model,
            feature_names=metadata.get("feature_names"),
            threshold=float(metadata.get("threshold", 0.50)),
            metadata=metadata,
        )

    def _align_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Align DataFrame columns to expected feature_names, inserting NaN for missing columns."""
        if not self.feature_names:
            return df
        aligned = df.copy()
        for col in self.feature_names:
            if col not in aligned.columns:
                aligned[col] = np.nan
        return aligned[self.feature_names]

    def predict_one(self, row: dict[str, Any] | pd.Series) -> dict[str, Any]:
        """Score a single account feature payload."""
        row_dict = row.to_dict() if isinstance(row, pd.Series) else dict(row)
        df = pd.DataFrame([row_dict])
        features = self._align_dataframe(df)
        probs, confs = predict_with_confidence(self.model, features)
        prob = float(round(float(probs[0]), 6))
        conf = float(round(float(confs[0]), 6))
        return {
            "churn_probability": prob,
            "confidence_score": conf,
            "risk_tier": classify_risk_tier(prob),
            "predicted_churn": bool(prob >= self.threshold),
            "threshold": self.threshold,
        }

    def predict_batch(self, data: pd.DataFrame | np.ndarray) -> pd.DataFrame:
        """Score a batch of accounts and return probabilities, confidence, tiers, and flags."""
        if isinstance(data, pd.DataFrame):
            features = self._align_dataframe(data)
            account_ids = data["account_id"].tolist() if "account_id" in data.columns else None
            index = data.index
        else:
            features = np.asarray(data)
            account_ids = None
            index = pd.RangeIndex(len(features))

        probs, confs = predict_with_confidence(self.model, features)
        out = pd.DataFrame(
            {
                "churn_probability": np.round(probs, 6),
                "confidence_score": np.round(confs, 6),
                "risk_tier": [classify_risk_tier(float(p)) for p in probs],
                "predicted_churn": [bool(float(p) >= self.threshold) for p in probs],
            },
            index=index,
        )
        if account_ids is not None:
            out.insert(0, "account_id", account_ids)
        return out
