"""Tests for drift monitoring, executive retention reporting, and batch/drift workers."""

from __future__ import annotations

import builtins
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.db import get_sqlite_connection
from src.data.generator import seed_sqlite_database
from src.explainability.shap_explainer import ShapChurnExplainer
from src.features.rfm_velocity import CANONICAL_FEATURES, CANONICAL_NUMERIC_FEATURES
from src.models.registry import ModelMetadata, save_model_artifact
from src.models.trainer import train_churn_model
from src.monitoring.drift import (
    classify_psi_status,
    compute_ks_test,
    compute_psi,
    evaluate_drift,
)
from src.reporting.retention_report import (
    generate_executive_retention_report,
    resolve_output_path,
    validate_report_slug,
    write_markdown_summary,
)
from src.workers.batch_score import run_batch_scoring
from src.workers.drift_check import run_drift_check
from tests.test_models import make_synthetic_temporal_churn_panel


def _make_numeric_feature_frame(n: int = 300, seed: int = 101) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "recency_days": rng.uniform(1.0, 25.0, size=n),
            "frequency_30d": rng.integers(8, 28, size=n).astype(float),
            "monetary_arr_usd": rng.uniform(12000.0, 60000.0, size=n),
            "seat_utilization_pct": rng.uniform(0.55, 0.95, size=n),
            "feature_velocity_7d_vs_30d": rng.normal(1.0, 0.15, size=n).clip(0.2, 2.0),
            "adoption_breadth_pct": rng.uniform(0.45, 0.95, size=n),
            "support_tickets_30d": rng.integers(0, 4, size=n).astype(float),
            "avg_ticket_sla_hours": rng.uniform(2.0, 12.0, size=n),
            "onboarding_completion_pct": rng.uniform(0.70, 1.0, size=n),
            "tenure_days": rng.integers(120, 900, size=n).astype(float),
            "churn_probability": rng.uniform(0.05, 0.35, size=n),
        }
    )


def test_psi_and_ks_drift_thresholds_stable_watch_alert() -> None:
    rng = np.random.default_rng(42)
    ref = rng.normal(0.0, 1.0, size=400)
    stable_cur = rng.normal(0.02, 1.0, size=400)
    alert_cur = rng.normal(2.5, 1.2, size=400)

    psi_stable = compute_psi(ref, stable_cur)
    assert psi_stable < 0.10
    assert classify_psi_status(psi_stable) == "stable"
    _, p_stable = compute_ks_test(ref, stable_cur)
    assert p_stable >= 0.01

    psi_alert = compute_psi(ref, alert_cur)
    assert psi_alert > 0.25
    assert classify_psi_status(psi_alert) == "alert"
    ks_stat, p_alert = compute_ks_test(ref, alert_cur)
    assert ks_stat > 0.5
    assert p_alert < 0.01

    # Construct a controlled watch-range shift (0.10 <= PSI <= 0.25) with small sample so KS stays >= 0.01
    watch_ref = np.linspace(0.0, 10.0, 50)
    # Shift ~30% of mass upward within [0, 10] across 5 bins -> moderate PSI without extreme KS
    watch_cur = np.concatenate(
        [
            np.linspace(0.1, 1.9, 5),
            np.linspace(2.1, 3.9, 8),
            np.linspace(4.1, 5.9, 10),
            np.linspace(6.1, 7.9, 12),
            np.linspace(8.1, 9.9, 15),
        ]
    )
    psi_watch = compute_psi(watch_ref, watch_cur, bins=5)
    assert 0.10 <= psi_watch <= 0.25
    assert classify_psi_status(psi_watch) == "watch"

    # Constant reference edge case
    assert compute_psi(np.ones(20), np.ones(20)) == 0.0
    assert compute_psi(np.ones(20), np.full(20, 5.0)) == 1.0


def test_evaluate_drift_with_evidently_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    ref_df = _make_numeric_feature_frame(n=600, seed=11)
    stable_df = _make_numeric_feature_frame(n=600, seed=12)

    stable_report = evaluate_drift(ref_df, stable_df, use_evidently=True)
    assert stable_report.overall_status == "stable"
    assert stable_report.alert_triggered is False
    assert stable_report.drifted_features == []
    assert len(stable_report.feature_results) == len(CANONICAL_NUMERIC_FEATURES)
    assert stable_report.prediction_drift is not None
    assert stable_report.evidently_used is True
    assert stable_report.evidently_summary is not None
    assert stable_report.evidently_summary["backend"] == "evidently"

    # Introduce strong drift on multiple features + prediction probability
    drifted_df = stable_df.copy()
    drifted_df["seat_utilization_pct"] = drifted_df["seat_utilization_pct"] * 0.25
    drifted_df["recency_days"] = drifted_df["recency_days"] + 45.0
    drifted_df["churn_probability"] = np.clip(drifted_df["churn_probability"] + 0.50, 0.0, 1.0)

    alert_report = evaluate_drift(ref_df, drifted_df, use_evidently=True)
    assert alert_report.overall_status == "alert"
    assert alert_report.alert_triggered is True
    assert alert_report.retraining_recommended is True
    assert "seat_utilization_pct" in alert_report.drifted_features
    assert "recency_days" in alert_report.drifted_features
    assert "churn_probability" in alert_report.drifted_features

    # Force evidently import failure to verify deterministic PSI/KS fallback
    real_import = builtins.__import__

    def _fail_evidently(name: str, *args: object, **kwargs: object) -> object:
        if name == "evidently" or name.startswith("evidently."):
            raise ImportError("simulated missing evidently")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _fail_evidently)
    fallback_report = evaluate_drift(ref_df, drifted_df, use_evidently=True)
    assert fallback_report.evidently_used is False
    assert fallback_report.evidently_error is not None
    assert fallback_report.overall_status == "alert"
    assert "seat_utilization_pct" in fallback_report.drifted_features


def test_report_path_traversal_and_slug_validation(tmp_path: Path) -> None:
    assert validate_report_slug("q4_retention-summary_2026") == "q4_retention-summary_2026"
    for bad_slug in ("", "../escape", "sub/dir", "sub\\dir", "bad.slug", "slug\x00"):
        with pytest.raises(ValueError):
            validate_report_slug(bad_slug)

    safe_file = resolve_output_path(tmp_path, "report.html", allowed_extensions=(".html",))
    assert safe_file == (tmp_path / "report.html").resolve()

    for bad_target in (
        "../outside.html",
        "nested/../../outside.html",
        "/etc/passwd.html",
        "C:\\temp\\evil.html",
        "evil\x00.html",
        ".",
    ):
        with pytest.raises(ValueError):
            resolve_output_path(tmp_path, bad_target)

    with pytest.raises(ValueError):
        resolve_output_path(tmp_path, "report.exe", allowed_extensions=(".html", ".pdf"))


def test_executive_retention_report_formats_charts_and_xss_escaping(tmp_path: Path) -> None:
    predictions_df = pd.DataFrame(
        [
            {
                "account_id": "acct_001",
                "company_name": "<script>alert('xss')</script> & Co",
                "churn_probability": 0.88,
                "risk_tier": "critical",
                "arr_usd": 120000.0,
                "top_driver": "seat_utilization_pct",
                "playbook_name": "Seat Workshop <img src=x onerror=alert(1)>",
                "channel": "csm_call",
            },
            {
                "account_id": "acct_002",
                "company_name": "Beta Health",
                "churn_probability": 0.56,
                "risk_tier": "high",
                "arr_usd": 45000.0,
                "top_driver": "avg_ticket_sla_hours",
            },
            {
                "account_id": "acct_003",
                "company_name": "Gamma Logistics",
                "churn_probability": 0.31,
                "risk_tier": "medium",
                "arr_usd": 22000.0,
                "top_driver": "onboarding_completion_pct",
            },
            {
                "account_id": "acct_004",
                "company_name": "Delta DevTools",
                "churn_probability": 0.12,
                "risk_tier": "low",
                "arr_usd": 85000.0,
                "top_driver": "recency_days",
            },
        ]
    )
    rng = np.random.default_rng(7)
    y_true = np.array([1, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 0])
    y_prob = np.clip(y_true * 0.65 + rng.uniform(0.05, 0.30, size=len(y_true)), 0.01, 0.99)

    artifacts = generate_executive_retention_report(
        predictions_df=predictions_df,
        output_dir=tmp_path,
        report_slug="exec_q4_report",
        title="Q4 Retention & Risk <script>alert(1)</script>",
        notes="Watch <b onmouseover=alert(1)>critical</b> accounts & ARR.",
        global_shap_importance=[
            {"feature": "seat_utilization_pct", "mean_abs_shap": 0.42},
            {"feature": "recency_days", "mean_abs_shap": 0.31},
            {"feature": "avg_ticket_sla_hours", "mean_abs_shap": 0.19},
        ],
        model_metrics={"roc_auc": 0.91, "f1": 0.84, "brier_score": 0.11},
        drift_summary={"overall_status": "watch", "alert_triggered": False, "drifted_features": []},
        y_true=y_true,
        y_prob=y_prob,
    )

    assert artifacts.markdown_path.exists()
    assert artifacts.html_path.exists()
    assert artifacts.pdf_path.exists()
    assert len(artifacts.chart_paths) == 3

    for chart_path in artifacts.chart_paths.values():
        assert chart_path.exists()
        assert chart_path.read_bytes().startswith(b"\x89PNG")

    md_text = artifacts.markdown_path.read_text(encoding="utf-8")
    assert "Portfolio KPI Summary" in md_text
    assert "acct_001" in md_text

    html_text = artifacts.html_path.read_text(encoding="utf-8")
    assert "<script>alert" not in html_text
    assert "&lt;script&gt;alert" in html_text
    assert "onerror=alert" in html_text and "<img src=x onerror=alert(1)>" not in html_text
    assert "data:image/png;base64," in html_text

    pdf_bytes = artifacts.pdf_path.read_bytes()
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 1000

    # Verify preserved helper
    legacy_md = write_markdown_summary(tmp_path / "legacy.md", "Legacy Title", "Legacy body")
    assert legacy_md.exists()
    assert "# Legacy Title" in legacy_md.read_text(encoding="utf-8")


def test_batch_score_and_drift_check_workers_end_to_end(tmp_path: Path) -> None:
    db_path = tmp_path / "churn_worker_test.db"
    seed_sqlite_database(db_path, n_accounts=35, n_days=100, seed=19)

    panel = make_synthetic_temporal_churn_panel(n_accounts_per_period=100, n_periods=4, seed=19)
    feats = list(CANONICAL_FEATURES)
    train_res = train_churn_model(panel, feature_cols=feats, model_type="xgboost", n_hpo_trials=0)

    model_dir = tmp_path / "models"
    meta = ModelMetadata(
        model_name="xgboost",
        model_type="xgboost",
        roc_auc=train_res.metrics["roc_auc"],
        pr_auc=train_res.metrics["pr_auc"],
        f1=train_res.metrics["f1"],
        brier_score=train_res.metrics["brier_score"],
        feature_names=feats,
        threshold=train_res.threshold,
        version="2.1.0",
    )
    save_model_artifact(train_res.model, model_dir, "xgboost", metadata=meta)

    # Confirm ShapChurnExplainer works on saved model
    _ = ShapChurnExplainer(train_res.model, feature_names=feats)

    ref_anchor = "2026-04-01T00:00:00+00:00"
    cur_anchor = "2026-05-15T00:00:00+00:00"

    ref_batch = run_batch_scoring(
        db_path=db_path,
        model_dir=model_dir,
        model_name="xgboost",
        anchor_date=ref_anchor,
    )
    cur_batch = run_batch_scoring(
        db_path=db_path,
        model_dir=model_dir,
        model_name="xgboost",
        anchor_date=cur_anchor,
    )

    assert ref_batch.accounts_scored > 0
    assert cur_batch.accounts_scored > 0
    assert cur_batch.model_version == "2.1.0"
    assert sum(cur_batch.risk_tier_counts.values()) == cur_batch.accounts_scored

    with get_sqlite_connection(db_path, read_only=True) as conn:
        pred_rows = conn.execute(
            "SELECT * FROM churn_predictions WHERE anchor_date = ?;",
            (cur_anchor,),
        ).fetchall()
        audit_rows = conn.execute("SELECT action FROM audit_logs;").fetchall()

    assert len(pred_rows) == cur_batch.accounts_scored
    parsed_drivers = json.loads(pred_rows[0]["top_shap_drivers"])
    assert len(parsed_drivers) >= 1
    assert {"feature", "shap_value", "value"}.issubset(parsed_drivers[0].keys())
    assert any(row["action"] == "batch_score" for row in audit_rows)

    drift_out_json = tmp_path / "reports" / "drift_audit.json"
    drift_summary = run_drift_check(
        db_path=db_path,
        reference_anchor_date=ref_anchor,
        current_anchor_date=cur_anchor,
        output_json_path=drift_out_json,
        use_evidently=True,
    )
    assert drift_out_json.exists()
    persisted_json = json.loads(drift_out_json.read_text(encoding="utf-8"))
    assert persisted_json["overall_status"] in {"stable", "watch", "alert"}
    assert "feature_results" in persisted_json
    assert persisted_json["prediction_drift"] is not None
    assert persisted_json["n_reference_rows"] == ref_batch.accounts_scored
    assert persisted_json["n_current_rows"] == cur_batch.accounts_scored
    assert drift_summary["overall_status"] == persisted_json["overall_status"]

    with get_sqlite_connection(db_path, read_only=True) as conn:
        drift_audits = conn.execute(
            "SELECT action FROM audit_logs WHERE action = 'drift_audit';"
        ).fetchall()
    assert len(drift_audits) == 1

    # Also verify run_drift_check alerts when comparing reference vs drifted DataFrame windows
    ref_win = _make_numeric_feature_frame(n=200, seed=55)
    drifted_win = ref_win.copy()
    drifted_win["recency_days"] = drifted_win["recency_days"] + 50.0
    drifted_win["churn_probability"] = np.clip(drifted_win["churn_probability"] + 0.55, 0.0, 1.0)
    df_drift_out = run_drift_check(
        reference_df=ref_win,
        current_df=drifted_win,
        use_evidently=False,
        write_audit_log=False,
    )
    assert df_drift_out["overall_status"] == "alert"
    assert df_drift_out["alert_triggered"] is True
    assert "recency_days" in df_drift_out["drifted_features"]
    assert "churn_probability" in df_drift_out["drifted_features"]

