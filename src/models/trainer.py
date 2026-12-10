"""XGBoost training pipeline with scale_pos_weight imbalance handling."""

from __future__ import annotations

from typing import Any
import numpy as np


def compute_scale_pos_weight(y: np.ndarray) -> float:
    """Compute N_neg / N_pos for binary classification."""
    pos = float(np.sum(y == 1))
    neg = float(np.sum(y == 0))
    return neg / max(pos, 1.0)


def build_xgb_classifier(y_train: np.ndarray | None = None, **params: Any) -> Any:
    """Instantiate an XGBClassifier with optional scale_pos_weight."""
    from xgboost import XGBClassifier

    defaults: dict[str, Any] = {
        "n_estimators": 200,
        "max_depth": 4,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "eval_metric": "aucpr",
        "random_state": 42,
    }
    if y_train is not None and "scale_pos_weight" not in params:
        defaults["scale_pos_weight"] = compute_scale_pos_weight(y_train)
    defaults.update(params)
    return XGBClassifier(**defaults)
