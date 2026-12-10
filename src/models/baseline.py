"""Logistic Regression baseline model."""

from __future__ import annotations

from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_logreg_baseline(max_iter: int = 1000, class_weight: str = "balanced") -> Pipeline:
    """Build a fold-safe Logistic Regression baseline pipeline."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=max_iter, class_weight=class_weight, random_state=42)),
        ]
    )
