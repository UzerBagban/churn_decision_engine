"""Tests for baseline LogReg, XGBoost, Optuna HPO, fold-safe SMOTE, calibration, registry, and predictor."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.features import CANONICAL_FEATURES
from src.models import (
    ChurnPredictor,
    ModelMetadata,
    build_logreg_baseline,
    build_xgb_pipeline,
    calibrate_prefit_model,
    classify_risk_tier,
    compute_calibration_metrics,
    compute_scale_pos_weight,
    list_model_artifacts,
    load_model_bundle,
    optimize_xgb_hyperparameters,
    save_model_artifact,
    train_churn_model,
    train_logreg_baseline,
    tune_threshold_for_expected_value,
    tune_threshold_for_f1,
)


def make_synthetic_temporal_churn_panel(
    n_accounts_per_period: int = 160,
    n_periods: int = 6,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a realistic imbalanced temporal B2B SaaS churn dataset."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2026-01-01", periods=n_periods, freq="MS", tz="UTC")
    tiers = np.array(["starter", "growth", "enterprise"])
    industries = np.array(["fintech", "healthtech", "devtools", "ecommerce", "logistics"])

    frames: list[pd.DataFrame] = []
    for p_idx, anchor in enumerate(dates):
        n = n_accounts_per_period
        plan_tier = rng.choice(tiers, size=n, p=[0.45, 0.35, 0.20])
        industry = rng.choice(industries, size=n)
        tenure_days = rng.integers(30, 1000, size=n)
        arr_usd = np.where(
            plan_tier == "enterprise",
            rng.uniform(48000, 160000, size=n),
            np.where(plan_tier == "growth", rng.uniform(12000, 48000, size=n), rng.uniform(3000, 12000, size=n)),
        )

        recency_days = rng.uniform(0.5, 65.0, size=n)
        frequency_30d = rng.integers(1, 28, size=n)
        seat_utilization_pct = rng.uniform(0.08, 0.98, size=n)
        feature_velocity_7d_vs_30d = rng.uniform(0.15, 2.2, size=n)
        adoption_breadth_pct = rng.uniform(0.1, 1.0, size=n)
        support_tickets_30d = rng.integers(0, 12, size=n)
        avg_ticket_sla_hours = rng.uniform(1.0, 56.0, size=n)
        onboarding_completion_pct = rng.uniform(0.15, 1.0, size=n)

        # Realistic non-linear churn risk signal with ~25% positive rate and clear behavioral drivers
        interaction = np.where((seat_utilization_pct < 0.38) & (recency_days > 28.0), 2.2, 0.0)
        sla_breach = np.where((avg_ticket_sla_hours > 24.0) & (support_tickets_30d >= 4), 1.6, 0.0)
        logit = (
            -2.1
            - 5.5 * (seat_utilization_pct - 0.48)
            + 0.11 * (recency_days - 24.0)
            - 3.6 * (onboarding_completion_pct - 0.62)
            + 0.075 * (avg_ticket_sla_hours - 18.0)
            - 1.6 * (feature_velocity_7d_vs_30d - 0.95)
            + 0.22 * (support_tickets_30d - 3.5)
            - 1.8 * (adoption_breadth_pct - 0.50)
            + interaction
            + sla_breach
            + np.where(plan_tier == "starter", 0.45, np.where(plan_tier == "enterprise", -0.45, 0.0))
            + rng.normal(0.0, 0.25, size=n)
        )
        prob = 1.0 / (1.0 + np.exp(-logit))
        churned = (rng.uniform(0.0, 1.0, size=n) < prob).astype(int)

        frames.append(
            pd.DataFrame(
                {
                    "account_id": [f"acct_p{p_idx}_{i:04d}" for i in range(n)],
                    "anchor_date": anchor,
                    "recency_days": recency_days,
                    "frequency_30d": frequency_30d,
                    "monetary_arr_usd": np.round(arr_usd, 2),
                    "seat_utilization_pct": seat_utilization_pct,
                    "feature_velocity_7d_vs_30d": feature_velocity_7d_vs_30d,
                    "adoption_breadth_pct": adoption_breadth_pct,
                    "support_tickets_30d": support_tickets_30d,
                    "avg_ticket_sla_hours": avg_ticket_sla_hours,
                    "onboarding_completion_pct": onboarding_completion_pct,
                    "tenure_days": tenure_days,
                    "plan_tier": plan_tier,
                    "industry": industry,
                    "churned": churned,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def test_logreg_baseline_pipeline_handles_mixed_types_and_missing() -> None:
    panel = make_synthetic_temporal_churn_panel(n_accounts_per_period=80, n_periods=3, seed=7)
    x = panel[list(CANONICAL_FEATURES)].copy()
    x.loc[0, "recency_days"] = np.nan
    x.loc[1, "plan_tier"] = None
    y = panel["churned"].to_numpy()

    pipe = build_logreg_baseline()
    pipe.fit(x, y)
    probs = pipe.predict_proba(x)[:, 1]
    assert probs.shape == (len(x),)
    assert np.all((probs >= 0.0) & (probs <= 1.0))

    np_pipe = train_logreg_baseline(x.select_dtypes(include=np.number).fillna(0.0).to_numpy(), y)
    assert np_pipe.predict_proba(np.zeros((2, 10))).shape == (2, 2)


def test_scale_pos_weight_and_smote_pipeline() -> None:
    y = np.array([0, 0, 0, 0, 1, 1])
    assert compute_scale_pos_weight(y) == 2.0

    panel = make_synthetic_temporal_churn_panel(n_accounts_per_period=80, n_periods=2, seed=11)
    x = panel[list(CANONICAL_FEATURES)]
    y_panel = panel["churned"].to_numpy()
    num_cols = [c for c in CANONICAL_FEATURES if pd.api.types.is_numeric_dtype(x[c])]
    cat_cols = [c for c in CANONICAL_FEATURES if c not in num_cols]

    smote_pipe = build_xgb_pipeline(
        y_train=y_panel,
        numeric_features=num_cols,
        categorical_features=cat_cols,
        use_smote=True,
        n_estimators=30,
    )
    smote_pipe.fit(x, y_panel)
    probs = smote_pipe.predict_proba(x.iloc[:5])[:, 1]
    assert probs.shape == (5,)


def test_optuna_hpo_and_fallback() -> None:
    panel = make_synthetic_temporal_churn_panel(n_accounts_per_period=90, n_periods=4, seed=19)
    feats = list(CANONICAL_FEATURES)

    fallback = optimize_xgb_hyperparameters(panel, feature_cols=feats, n_trials=0, n_splits=2)
    assert fallback["used_optuna"] is False
    assert fallback["n_trials_completed"] == 0
    assert "n_estimators" in fallback["best_params"]

    optuna_res = optimize_xgb_hyperparameters(
        panel, feature_cols=feats, n_trials=4, n_splits=2, metric="roc_auc"
    )
    assert optuna_res["used_optuna"] is True
    assert optuna_res["n_trials_completed"] == 4
    assert 0.5 <= optuna_res["best_score"] <= 1.0


def test_synthetic_temporal_benchmark_meets_roc_auc_and_f1_gates() -> None:
    panel = make_synthetic_temporal_churn_panel(n_accounts_per_period=250, n_periods=6, seed=42)
    feats = list(CANONICAL_FEATURES)

    xgb_res = train_churn_model(
        panel,
        feature_cols=feats,
        model_type="xgboost",
        calibration_method="sigmoid",
        threshold_objective="f1",
        n_hpo_trials=5,
        hpo_metric="pr_auc",
        use_smote=False,
    )
    assert xgb_res.metrics["roc_auc"] > 0.85, f"Expected ROC-AUC > 0.85, got {xgb_res.metrics}"
    assert xgb_res.metrics["f1"] > 0.80, f"Expected F1 > 0.80, got {xgb_res.metrics}"
    assert 0.0 <= xgb_res.metrics["brier_score"] <= 0.25

    logreg_res = train_churn_model(
        panel,
        feature_cols=feats,
        model_type="logistic_regression",
        calibration_method="isotonic",
        threshold_objective="f1",
    )
    assert logreg_res.metrics["roc_auc"] > 0.85


def test_calibration_thresholds_registry_and_predictor(tmp_path: Path) -> None:
    panel = make_synthetic_temporal_churn_panel(n_accounts_per_period=150, n_periods=5, seed=99)
    feats = list(CANONICAL_FEATURES)
    result = train_churn_model(panel, feature_cols=feats, model_type="xgboost", n_hpo_trials=0)

    cal_probs = result.model.predict_proba(panel[feats])[:, 1]
    y_all = panel["churned"].to_numpy()
    cal_metrics = compute_calibration_metrics(y_all, cal_probs)
    assert 0.0 <= cal_metrics["ece"] <= 0.5

    t_f1, best_f1 = tune_threshold_for_f1(y_all, cal_probs)
    assert 0.05 <= t_f1 <= 0.95 and best_f1 > 0.70

    t_ev, best_ev = tune_threshold_for_expected_value(
        y_all, cal_probs, arr_usd=panel["monetary_arr_usd"].to_numpy()
    )
    assert 0.05 <= t_ev <= 0.95 and best_ev > 0.0

    # Also test direct calibrate_prefit_model call
    cal2 = calibrate_prefit_model(result.raw_pipeline, panel[feats].iloc[:100], y_all[:100], method="isotonic")
    assert cal2.predict_proba(panel[feats].iloc[:5]).shape == (5, 2)

    meta = ModelMetadata(
        model_name="xgb_churn_v1",
        model_type=result.model_type,
        roc_auc=result.metrics["roc_auc"],
        pr_auc=result.metrics["pr_auc"],
        f1=result.metrics["f1"],
        brier_score=result.metrics["brier_score"],
        feature_names=result.feature_names,
        threshold=result.threshold,
    )
    save_model_artifact(result.model, tmp_path, "xgb_churn_v1", metadata=meta)
    assert list_model_artifacts(tmp_path) == ["xgb_churn_v1"]

    loaded_model, loaded_meta = load_model_bundle(tmp_path, "xgb_churn_v1")
    assert loaded_meta["roc_auc"] == result.metrics["roc_auc"]
    assert loaded_model is not None

    predictor = ChurnPredictor.from_registry(tmp_path, "xgb_churn_v1")
    one = predictor.predict_one(panel[feats].iloc[0].to_dict())
    assert set(one.keys()) == {"churn_probability", "confidence_score", "risk_tier", "predicted_churn", "threshold"}
    assert one["risk_tier"] in {"low", "medium", "high", "critical"}

    batch = predictor.predict_batch(panel.iloc[:10])
    assert len(batch) == 10
    assert "account_id" in batch.columns
    assert classify_risk_tier(0.8) == "critical"
    assert classify_risk_tier(0.5) == "high"
    assert classify_risk_tier(0.3) == "medium"
    assert classify_risk_tier(0.1) == "low"
