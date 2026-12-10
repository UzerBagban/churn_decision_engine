"""TreeSHAP explainability and DiCE counterfactual recourse."""

from src.explainability.counterfactuals import (
    IMMUTABLE_FEATURES,
    MUTABLE_FEATURE_BOUNDS,
    CounterfactualGenerator,
    build_actionable_features_list,
    generate_actionable_counterfactuals,
    generate_counterfactual_stub,
)
from src.explainability.shap_explainer import ShapChurnExplainer

__all__ = [
    "CounterfactualGenerator",
    "IMMUTABLE_FEATURES",
    "MUTABLE_FEATURE_BOUNDS",
    "ShapChurnExplainer",
    "build_actionable_features_list",
    "generate_actionable_counterfactuals",
    "generate_counterfactual_stub",
]
