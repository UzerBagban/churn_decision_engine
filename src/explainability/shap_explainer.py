"""TreeSHAP explainer wrapper for low-latency local and global attributions."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd


def _unwrap_model_components(model: Any) -> tuple[Any, Any | None]:
    """Unwrap CalibratedClassifierCV / FrozenEstimator / Pipeline to (tree_model, preprocessor)."""
    current = model
    if hasattr(current, "calibrated_classifiers_") and current.calibrated_classifiers_:
        current = current.calibrated_classifiers_[0].estimator
    if hasattr(current, "estimator") and type(current).__name__ in {
        "FrozenEstimator",
        "CalibratedClassifierCV",
    }:
        current = current.estimator

    preprocessor = None
    if hasattr(current, "named_steps"):
        preprocessor = current.named_steps.get("preprocessor")
        current = current.named_steps.get("clf", current)

    return current, preprocessor


def _create_tree_explainer(tree_model: Any) -> Any:
    """Create shap.TreeExplainer handling xgboost >= 2.0/3.0 base_score formats."""
    import shap

    try:
        return shap.TreeExplainer(tree_model, feature_perturbation="tree_path_dependent")
    except ValueError as exc:
        if "could not convert string to float" not in str(exc) or not hasattr(tree_model, "get_booster"):
            raise
        booster = tree_model.get_booster()
        cfg = json.loads(booster.save_config())
        lmp = cfg.get("learner", {}).get("learner_model_param", {})
        base_score = lmp.get("base_score")
        if isinstance(base_score, str) and base_score.startswith("[") and base_score.endswith("]"):
            inner = base_score.strip("[]").split(",")[0].strip()
            lmp["base_score"] = str(float(inner))
            booster.load_config(json.dumps(cfg))
        return shap.TreeExplainer(tree_model, feature_perturbation="tree_path_dependent")


class ShapChurnExplainer:
    """Wraps shap.TreeExplainer with path-dependent perturbation for real-time API calls."""

    def __init__(self, tree_model: Any, feature_names: list[str]) -> None:
        self.feature_names = list(feature_names)
        self._tree_model, self._preprocessor = _unwrap_model_components(tree_model)
        self._explainer = _create_tree_explainer(self._tree_model)
        self._transformed_names = self._resolve_transformed_names()

    def _resolve_transformed_names(self) -> list[str]:
        if self._preprocessor is not None and hasattr(self._preprocessor, "get_feature_names_out"):
            return [str(name) for name in self._preprocessor.get_feature_names_out()]
        return list(self.feature_names)

    def _transform_input(self, data: np.ndarray | pd.DataFrame) -> np.ndarray:
        if self._preprocessor is not None:
            if not isinstance(data, pd.DataFrame):
                df = pd.DataFrame(np.asarray(data), columns=self.feature_names)
            else:
                df = data[self.feature_names] if all(c in data.columns for c in self.feature_names) else data
            return np.asarray(self._preprocessor.transform(df), dtype=float)
        if isinstance(data, pd.DataFrame):
            return data[self.feature_names].to_numpy(dtype=float)
        return np.asarray(data, dtype=float)

    def _extract_shap_matrix(self, transformed: np.ndarray) -> np.ndarray:
        values = np.asarray(self._explainer.shap_values(transformed))
        if values.ndim == 3:
            # Binary classifiers can return (2, n, f) or (n, f, 2) depending on shap/model version
            if values.shape[0] == 2 and values.shape[1] == transformed.shape[0]:
                values = values[1]
            elif values.shape[-1] == 2:
                values = values[:, :, 1]
        if values.ndim == 1:
            values = values.reshape(1, -1)
        return values

    def _aggregate_to_original_features(self, shap_matrix: np.ndarray) -> np.ndarray:
        """Sum transformed (e.g. one-hot encoded) SHAP values back to original feature_names."""
        if self._preprocessor is None or len(self._transformed_names) == len(self.feature_names):
            return shap_matrix

        n_samples = shap_matrix.shape[0]
        agg = np.zeros((n_samples, len(self.feature_names)), dtype=float)
        feat_index = {name: idx for idx, name in enumerate(self.feature_names)}

        for t_idx, t_name in enumerate(self._transformed_names):
            raw_name = t_name.split("__", 1)[1] if "__" in t_name else t_name
            if raw_name in feat_index:
                agg[:, feat_index[raw_name]] += shap_matrix[:, t_idx]
            else:
                # Match longest original feature prefix (e.g., plan_tier_enterprise -> plan_tier)
                matched = None
                for orig in sorted(self.feature_names, key=len, reverse=True):
                    if raw_name == orig or raw_name.startswith(f"{orig}_"):
                        matched = orig
                        break
                if matched is not None:
                    agg[:, feat_index[matched]] += shap_matrix[:, t_idx]
        return agg

    def explain_batch(self, rows: np.ndarray | pd.DataFrame) -> np.ndarray:
        """Compute local SHAP attributions for a batch of rows in original feature space."""
        transformed = self._transform_input(rows)
        shap_matrix = self._extract_shap_matrix(transformed)
        return self._aggregate_to_original_features(shap_matrix)

    def explain_instance(
        self,
        row: np.ndarray | pd.DataFrame | pd.Series | dict[str, Any],
        top_k: int = 5,
    ) -> list[dict[str, float | str]]:
        """Return top-k SHAP feature attributions sorted by absolute impact."""
        if isinstance(row, dict):
            row_df = pd.DataFrame([row])
            flat_vals = [row.get(name, np.nan) for name in self.feature_names]
            shap_matrix = self.explain_batch(row_df)
        elif isinstance(row, pd.Series):
            row_df = pd.DataFrame([row.to_dict()])
            flat_vals = [row.get(name, np.nan) for name in self.feature_names]
            shap_matrix = self.explain_batch(row_df)
        elif isinstance(row, pd.DataFrame):
            row_df = row.iloc[[0]]
            flat_vals = [row_df.iloc[0].get(name, np.nan) for name in self.feature_names]
            shap_matrix = self.explain_batch(row_df)
        else:
            arr = np.asarray(row, dtype=float).reshape(1, -1)
            flat_vals = arr.reshape(-1).tolist()
            shap_matrix = self.explain_batch(arr)

        flat_shap = shap_matrix.reshape(-1)
        ranked = sorted(
            zip(self.feature_names, flat_shap, flat_vals),
            key=lambda item: abs(float(item[1])),
            reverse=True,
        )[:top_k]

        attributions: list[dict[str, float | str]] = []
        for name, sv, val in ranked:
            formatted_val: float | str
            if isinstance(val, (int, float, np.number)) and not pd.isna(val):
                formatted_val = round(float(val), 6)
            else:
                formatted_val = str(val)
            attributions.append(
                {
                    "feature": name,
                    "shap_value": round(float(sv), 6),
                    "value": formatted_val,
                }
            )
        return attributions

    def global_importance(
        self,
        rows: np.ndarray | pd.DataFrame,
        top_k: int | None = None,
    ) -> list[dict[str, float | str]]:
        """Return global feature importances ranked by mean(|SHAP|) descending."""
        shap_matrix = self.explain_batch(rows)
        mean_abs = np.mean(np.abs(shap_matrix), axis=0)
        ranked = sorted(
            zip(self.feature_names, mean_abs),
            key=lambda item: float(item[1]),
            reverse=True,
        )
        if top_k is not None:
            ranked = ranked[:top_k]
        return [
            {"feature": name, "mean_abs_shap": round(float(score), 6)}
            for name, score in ranked
        ]
