"""Logistic Regression baseline model with ColumnTransformer preprocessing."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_feature_preprocessor(
    numeric_features: list[str] | tuple[str, ...] | None = None,
    categorical_features: list[str] | tuple[str, ...] | None = None,
    scale_numeric: bool = True,
) -> ColumnTransformer:
    """Build a fold-safe ColumnTransformer for numeric and categorical features."""
    num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    num_transformer = Pipeline(steps=num_steps)

    cat_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    num_selector: Any = (
        list(numeric_features)
        if numeric_features is not None
        else make_column_selector(dtype_include=np.number)
    )
    cat_selector: Any = (
        list(categorical_features)
        if categorical_features is not None
        else make_column_selector(dtype_exclude=np.number)
    )

    transformers: list[tuple[str, Any, Any]] = []
    if numeric_features is None or len(numeric_features) > 0:
        transformers.append(("num", num_transformer, num_selector))
    if categorical_features is None or len(categorical_features) > 0:
        transformers.append(("cat", cat_transformer, cat_selector))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def build_logreg_baseline(
    max_iter: int = 1000,
    class_weight: str | dict[int, float] | None = "balanced",
    numeric_features: list[str] | tuple[str, ...] | None = None,
    categorical_features: list[str] | tuple[str, ...] | None = None,
    c: float = 1.0,
) -> Pipeline:
    """Build a fold-safe Logistic Regression baseline pipeline with ColumnTransformer."""
    preprocessor = build_feature_preprocessor(
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        scale_numeric=True,
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "clf",
                LogisticRegression(
                    C=c,
                    max_iter=max_iter,
                    class_weight=class_weight,
                    random_state=42,
                ),
            ),
        ]
    )


def train_logreg_baseline(
    x_train: pd.DataFrame | np.ndarray,
    y_train: pd.Series | np.ndarray,
    numeric_features: list[str] | tuple[str, ...] | None = None,
    categorical_features: list[str] | tuple[str, ...] | None = None,
    max_iter: int = 1000,
    class_weight: str | dict[int, float] | None = "balanced",
    c: float = 1.0,
) -> Pipeline:
    """Fit and return a Logistic Regression baseline pipeline."""
    if isinstance(x_train, np.ndarray) and numeric_features is None and categorical_features is None:
        pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=c,
                        max_iter=max_iter,
                        class_weight=class_weight,
                        random_state=42,
                    ),
                ),
            ]
        )
    else:
        pipe = build_logreg_baseline(
            max_iter=max_iter,
            class_weight=class_weight,
            numeric_features=numeric_features,
            categorical_features=categorical_features,
            c=c,
        )
    pipe.fit(x_train, np.asarray(y_train))
    return pipe
