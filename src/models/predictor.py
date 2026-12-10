"""Real-time and batch churn scoring utilities."""

from __future__ import annotations

from typing import Any
import numpy as np


def classify_risk_tier(probability: float) -> str:
    """Map calibrated churn probability to a business risk tier."""
    if probability >= 0.70:
        return "critical"
    if probability >= 0.45:
        return "high"
    if probability >= 0.25:
        return "medium"
    return "low"


def predict_with_confidence(model: Any, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return churn probabilities and margin-based confidence scores in [0, 1]."""
    probs = model.predict_proba(features)[:, 1]
    confidence = np.abs(probs - 0.5) * 2.0
    return probs, confidence
