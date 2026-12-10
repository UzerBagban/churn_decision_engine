"""Tests for TreeSHAP explainability and constrained counterfactual recourse."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from src.explainability import (
    IMMUTABLE_FEATURES,
    MUTABLE_FEATURE_BOUNDS,
    CounterfactualGenerator,
    ShapChurnExplainer,
    build_actionable_features_list,
    generate_actionable_counterfactuals,
    generate_counterfactual_stub,
)
from src.features import CANONICAL_FEATURES
from src.models import train_churn_model
from tests.test_models import make_synthetic_temporal_churn_panel


def test_shap_explainer_local_global_and_latency() -> None:
    panel = make_synthetic_temporal_churn_panel(n_accounts_per_period=120, n_periods=4, seed=21)
    feats = list(CANONICAL_FEATURES)
    result = train_churn_model(panel, feature_cols=feats, model_type="xgboost", n_hpo_trials=0)

    # Works directly on calibrated wrapper (unwraps FrozenEstimator + Pipeline + XGBClassifier)
    explainer = ShapChurnExplainer(result.model, feature_names=feats)

    sample_row = panel[feats].iloc[0]
    t0 = time.perf_counter()
    local_top = explainer.explain_instance(sample_row, top_k=5)
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.0
    assert len(local_top) == 5
    assert all("feature" in d and "shap_value" in d and "value" in d for d in local_top)

    # Also test dict and raw numpy input on unwrapped tree estimator
    numeric_feats = [c for c in feats if pd.api.types.is_numeric_dtype(panel[c])]
    from src.models import build_xgb_classifier

    raw_x = panel[numeric_feats].to_numpy(dtype=float)
    raw_y = panel["churned"].to_numpy(dtype=int)
    raw_xgb = build_xgb_classifier(raw_y, n_estimators=30, max_depth=3).fit(raw_x, raw_y)
    raw_exp = ShapChurnExplainer(raw_xgb, feature_names=numeric_feats)
    raw_top = raw_exp.explain_instance(raw_x[0], top_k=3)
    assert len(raw_top) == 3

    global_imp = explainer.global_importance(panel[feats].iloc[:40], top_k=6)
    assert len(global_imp) == 6
    scores = [item["mean_abs_shap"] for item in global_imp]
    assert scores == sorted(scores, reverse=True)


def test_counterfactuals_lock_immutable_features_and_respect_bounds() -> None:
    panel = make_synthetic_temporal_churn_panel(n_accounts_per_period=120, n_periods=4, seed=33)
    feats = list(CANONICAL_FEATURES)
    result = train_churn_model(panel, feature_cols=feats, model_type="xgboost", n_hpo_trials=0)

    actionable = build_actionable_features_list(feats)
    for imm in IMMUTABLE_FEATURES:
        assert imm not in actionable

    stub = generate_counterfactual_stub(
        {"seat_utilization_pct": 0.2, "onboarding_completion_pct": 0.4, "avg_ticket_sla_hours": 24.0}
    )
    assert set(stub.keys()) == {"seat_utilization_pct", "onboarding_completion_pct", "avg_ticket_sla_hours"}

    # Construct a clearly high-risk account
    high_risk = panel[feats].iloc[0].to_dict()
    high_risk["seat_utilization_pct"] = 0.12
    high_risk["recency_days"] = 58.0
    high_risk["onboarding_completion_pct"] = 0.25
    high_risk["avg_ticket_sla_hours"] = 48.0
    high_risk["feature_velocity_7d_vs_30d"] = 0.2
    high_risk["plan_tier"] = "starter"
    high_risk["industry"] = "fintech"
    high_risk["tenure_days"] = 365
    high_risk["monetary_arr_usd"] = 18500.0

    train_slice = panel[feats + ["churned"]].iloc[:200]
    generator = CounterfactualGenerator(
        model=result.model,
        training_data=train_slice,
        target_col="churned",
        threshold=result.threshold,
    )

    vary = generator.get_features_to_vary()
    permitted = generator.get_permitted_range(vary)
    assert set(vary) == set(permitted.keys())
    for imm in IMMUTABLE_FEATURES:
        assert imm not in vary
        assert imm not in permitted

    # Test both perturbation and auto (dice-ml or perturbation fallback)
    for method in ("perturbation", "auto"):
        cf_out = generator.generate_counterfactuals(
            high_risk,
            total_cfs=2,
            desired_class=0,
            method=method,
        )
        assert len(cf_out["counterfactuals"]) >= 1
        assert cf_out["target_probability"] < cf_out["original_probability"]
        for imm in IMMUTABLE_FEATURES:
            assert imm not in cf_out["features_to_vary"]

        for cf in cf_out["counterfactuals"]:
            vals = cf["values"]
            for imm in IMMUTABLE_FEATURES:
                assert vals[imm] == high_risk[imm]
            for feat in vary:
                low, high = MUTABLE_FEATURE_BOUNDS[feat]
                assert low - 1e-6 <= float(vals[feat]) <= high + 1e-6

    convenience = generate_actionable_counterfactuals(
        model=result.model,
        training_data=train_slice,
        instance=high_risk,
        total_cfs=1,
        threshold=result.threshold,
        method="auto",
    )
    assert len(convenience["counterfactuals"]) == 1
