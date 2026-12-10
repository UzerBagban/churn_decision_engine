"""TreeSHAP explainer wrapper for low-latency real-time attribution."""

from __future__ import annotations

from typing import Any
import numpy as np


class ShapChurnExplainer:
    """Wraps shap.TreeExplainer with path-dependent perturbation for real-time API calls."""

    def __init__(self, tree_model: Any, feature_names: list[str]) -> None:
        import shap

        self.feature_names = feature_names
        self._explainer = shap.TreeExplainer(tree_model, feature_perturbation="tree_path_dependent")

    def explain_instance(self, row: np.ndarray, top_k: int = 5) -> list[dict[str, float | str]]:
        """Return top-k SHAP feature attributions sorted by absolute impact."""
        values = np.asarray(self._explainer.shap_values(row.reshape(1, -1)))
        if values.ndim == 3:
            values = values[1]
        flat_shap = values.reshape(-1)
        flat_vals = row.reshape(-1)
        ranked = sorted(
            zip(self.feature_names, flat_shap, flat_vals),
            key=lambda item: abs(float(item[1])),
            reverse=True,
        )[:top_k]
        return [
            {"feature": name, "shap_value": round(float(sv), 6), "value": round(float(val), 6)}
            for name, sv, val in ranked
        ]
