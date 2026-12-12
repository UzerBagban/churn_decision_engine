"""End-to-end QA validation suite for the Churn Decision Engine."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import pandas as pd
import pytest

from src.api.app import create_app
from src.config import AppConfig, get_config
from src.data.db import get_sqlite_connection, get_table_counts
from src.data.generator import seed_sqlite_database
from src.data.scraper import RAVENSTACK_URLS
from src.explainability.counterfactuals import IMMUTABLE_FEATURES
from src.explainability.shap_explainer import ShapChurnExplainer
from src.features.rfm_velocity import CANONICAL_FEATURES
from src.features.temporal_split import temporal_train_cal_test_split
from src.main import build_temporal_training_panel
from src.main import main as cli_main
from src.models.registry import ModelMetadata, load_model_bundle, save_model_artifact
from src.models.trainer import train_churn_model
from src.reporting.retention_report import generate_executive_retention_report
from src.workers.batch_score import run_batch_scoring
from src.workers.drift_check import run_drift_check


def test_e2e_full_decision_engine_pipeline(tmp_path: Path) -> None:
    """Validate seeding, walk-forward training, workers, reporting, and FastAPI serving end-to-end."""
    db_path = tmp_path / "e2e_churn.db"
    model_dir = tmp_path / "models"
    report_dir = tmp_path / "reports"
    cfg = get_config()

    # 1. Seed temporary SQLite database
    seed_counts = seed_sqlite_database(db_path=db_path, n_accounts=300, n_days=120, seed=42)
    assert seed_counts["accounts"] == 300
    assert seed_counts["usage_events"] > 0
    assert seed_counts["churn_labels"] > 0

    # 2. Build temporal panel, run walk-forward HPO training, check quality gates, and save bundle
    panel_df = build_temporal_training_panel(
        db_path=db_path,
        observation_days=cfg.observation_window_days,
    )
    feature_cols = list(CANONICAL_FEATURES)
    train_res = train_churn_model(
        df=panel_df,
        feature_cols=feature_cols,
        target_col="churned",
        date_col="anchor_date",
        model_type="xgboost",
        calibration_method="sigmoid",
        threshold_objective="f1",
        n_hpo_trials=3,
        hpo_metric="pr_auc",
        random_state=42,
    )
    assert train_res.metrics["roc_auc"] > 0.85, f"Expected ROC-AUC > 0.85, got {train_res.metrics}"
    assert train_res.metrics["f1"] > 0.80, f"Expected F1 > 0.80, got {train_res.metrics}"
    assert 0.0 <= train_res.metrics["brier_score"] <= 0.25

    metadata = ModelMetadata(
        model_name="xgb_churn_v1",
        model_type=train_res.model_type,
        roc_auc=train_res.metrics["roc_auc"],
        pr_auc=train_res.metrics["pr_auc"],
        f1=train_res.metrics["f1"],
        brier_score=train_res.metrics["brier_score"],
        feature_names=train_res.feature_names,
        threshold=train_res.threshold,
        extra={"best_params": train_res.best_params},
    )
    artifact_path = save_model_artifact(
        model=train_res.model,
        model_dir=model_dir,
        name="xgb_churn_v1",
        metadata=metadata,
    )
    assert artifact_path.exists()
    assert (model_dir / "xgb_churn_v1.meta.json").exists()
    loaded_model, loaded_meta = load_model_bundle(model_dir, "xgb_churn_v1")
    assert loaded_model is not None
    assert loaded_meta["roc_auc"] == train_res.metrics["roc_auc"]

    # 3. Run batch scoring worker across two temporal anchors
    ref_anchor = "2026-03-01T00:00:00+00:00"
    cur_anchor = "2026-04-01T00:00:00+00:00"
    ref_batch = run_batch_scoring(
        db_path=db_path,
        model_dir=model_dir,
        model_name="xgb_churn_v1",
        anchor_date=ref_anchor,
    )
    cur_batch = run_batch_scoring(
        db_path=db_path,
        model_dir=model_dir,
        model_name="xgb_churn_v1",
        anchor_date=cur_anchor,
    )
    assert ref_batch.accounts_scored > 0
    assert cur_batch.accounts_scored > 0
    assert sum(cur_batch.risk_tier_counts.values()) == cur_batch.accounts_scored
    assert not cur_batch.predictions.empty

    with get_sqlite_connection(db_path, read_only=True) as conn:
        pred_count = conn.execute(
            "SELECT COUNT(*) AS cnt FROM churn_predictions WHERE anchor_date = ?;",
            (cur_anchor,),
        ).fetchone()["cnt"]
        audit_actions = {
            row["action"]
            for row in conn.execute("SELECT action FROM audit_logs;").fetchall()
        }
    assert pred_count == cur_batch.accounts_scored
    assert "batch_score" in audit_actions

    # 4. Run drift check worker between reference and current windows
    drift_json_path = report_dir / "drift_audit.json"
    drift_html_path = report_dir / "evidently_drift.html"
    drift_summary = run_drift_check(
        db_path=db_path,
        reference_anchor_date=ref_anchor,
        current_anchor_date=cur_anchor,
        output_json_path=drift_json_path,
        evidently_html_path=drift_html_path,
        use_evidently=True,
    )
    assert drift_json_path.exists()
    persisted_drift = json.loads(drift_json_path.read_text(encoding="utf-8"))
    assert persisted_drift["overall_status"] in {"stable", "watch", "alert"}
    assert persisted_drift["n_reference_rows"] == ref_batch.accounts_scored
    assert persisted_drift["n_current_rows"] == cur_batch.accounts_scored
    assert persisted_drift["prediction_drift"] is not None
    assert drift_summary["overall_status"] == persisted_drift["overall_status"]

    with get_sqlite_connection(db_path, read_only=True) as conn:
        drift_audits = conn.execute(
            "SELECT COUNT(*) AS cnt FROM audit_logs WHERE action = 'drift_audit';"
        ).fetchone()["cnt"]
    assert drift_audits == 1

    # 5. Generate executive retention report (.md, .html, .pdf, .png charts)
    explainer = ShapChurnExplainer(train_res.model, feature_names=feature_cols)
    global_shap = explainer.global_importance(panel_df[feature_cols].head(60), top_k=5)
    _, _, test_df = temporal_train_cal_test_split(panel_df, date_col="anchor_date")
    y_test = test_df["churned"].to_numpy(dtype=int)
    test_probs = train_res.model.predict_proba(test_df[feature_cols])[:, 1]

    artifacts = generate_executive_retention_report(
        predictions_df=cur_batch.predictions,
        output_dir=report_dir,
        report_slug="e2e_retention_report",
        title="E2E Retention Risk Audit",
        global_shap_importance=global_shap,
        model_metrics=train_res.metrics,
        drift_summary=drift_summary,
        y_true=y_test,
        y_prob=test_probs,
    )
    assert artifacts.markdown_path.exists()
    assert artifacts.html_path.exists()
    assert artifacts.pdf_path.exists()
    assert len(artifacts.chart_paths) == 3
    for chart_path in artifacts.chart_paths.values():
        assert chart_path.exists()
        assert chart_path.read_bytes().startswith(b"\x89PNG")
    assert "data:image/png;base64," in artifacts.html_path.read_text(encoding="utf-8")
    assert artifacts.pdf_path.read_bytes().startswith(b"%PDF-")

    # 6. Exercise FastAPI endpoints via TestClient backed by trained model + seeded DB
    api_cfg = AppConfig(db_path=db_path, model_dir=model_dir, redis_url="")
    app = create_app(api_cfg)
    with TestClient(app) as client:
        health_resp = client.get("/api/health")
        assert health_resp.status_code == 200
        health_body = health_resp.json()
        assert health_body["status"] == "ok"
        assert health_body["model_loaded"] is True
        assert health_body["model_mode"] == "trained"
        assert health_body["explainer_ready"] is True

        eval_resp = client.get("/api/model-evaluation")
        assert eval_resp.status_code == 200
        eval_body = eval_resp.json()
        assert eval_body["status"] == "evaluated"
        assert eval_body["model_name"] == "xgb_churn_v1"
        assert eval_body["roc_auc"] > 0.85
        assert eval_body["f1"] > 0.80

        customers_resp = client.get("/api/customers", params={"limit": 10})
        assert customers_resp.status_code == 200
        customers_body = customers_resp.json()
        assert customers_body["total"] == 300
        assert len(customers_body["customers"]) == 10
        target_account_id = customers_body["customers"][0]["account_id"]

        predict_payload = {
            "account_id": target_account_id,
            "arr_usd": 75000.0,
            "recency_days": 45.0,
            "frequency_30d": 3,
            "seat_utilization_pct": 0.22,
            "feature_velocity_7d_vs_30d": 0.35,
            "adoption_breadth_pct": 0.25,
            "support_tickets_30d": 6,
            "avg_ticket_sla_hours": 32.0,
            "onboarding_completion_pct": 0.40,
            "tenure_days": 365,
            "plan_tier": "enterprise",
            "industry": "fintech",
        }
        predict_resp = client.post("/api/predict", json=predict_payload)
        assert predict_resp.status_code == 200
        predict_body = predict_resp.json()
        assert predict_body["account_id"] == target_account_id
        assert predict_body["model_version"].startswith("xgb_churn_v1:")
        assert 0.0 <= predict_body["churn_probability"] <= 1.0
        assert len(predict_body["top_shap_drivers"]) == 5
        assert predict_body["cached"] is False

        predict_cached_resp = client.post("/api/predict", json=predict_payload)
        assert predict_cached_resp.status_code == 200
        assert predict_cached_resp.json()["cached"] is True

        explain_resp = client.post(
            "/api/explain",
            json={**predict_payload, "top_k": 5, "total_cfs": 2, "method": "perturbation"},
        )
        assert explain_resp.status_code == 200
        explain_body = explain_resp.json()
        assert len(explain_body["shap_attributions"]) == 5
        assert len(explain_body["counterfactuals"]) >= 1
        for imm in IMMUTABLE_FEATURES:
            assert imm in explain_body["immutable_features"]
            assert imm not in explain_body["features_to_vary"]

        strategies_resp = client.get("/api/strategies", params={"limit": 10})
        assert strategies_resp.status_code == 200
        strategies_body = strategies_resp.json()
        assert strategies_body["total"] >= 1
        esvs = [item["expected_save_value_usd"] for item in strategies_body["strategies"]]
        assert esvs == sorted(esvs, reverse=True)


def test_e2e_cli_seed_train_score_evaluate_workflow(tmp_path: Path) -> None:
    """Validate src.main CLI --seed, --train, --score, and --evaluate end-to-end in tmp_path."""
    db_path = tmp_path / "cli_e2e.db"
    model_dir = tmp_path / "cli_models"

    assert (
        cli_main(
            [
                "--seed",
                "--db-path",
                str(db_path),
                "--n-accounts",
                "300",
                "--n-days",
                "120",
                "--random-seed",
                "42",
            ]
        )
        == 0
    )
    assert get_table_counts(db_path)["accounts"] == 300

    assert (
        cli_main(
            [
                "--train",
                "--db-path",
                str(db_path),
                "--model-dir",
                str(model_dir),
                "--model-name",
                "xgb_churn_v1",
                "--n-hpo-trials",
                "0",
                "--random-seed",
                "42",
            ]
        )
        == 0
    )
    meta = json.loads((model_dir / "xgb_churn_v1.meta.json").read_text(encoding="utf-8"))
    assert meta["roc_auc"] > 0.85
    assert meta["f1"] > 0.80

    assert cli_main(["--score", "--db-path", str(db_path), "--model-dir", str(model_dir)]) == 0
    counts = get_table_counts(db_path)
    assert counts["churn_predictions"] == 300
    assert counts["save_plays"] > 0

    assert cli_main(["--evaluate", "--db-path", str(db_path), "--model-dir", str(model_dir)]) == 0


def _build_offline_ravenstack_csv_map() -> dict[str, bytes]:
    """Build deterministic multi-anchor RavenStack CSV payloads for offline CI testing."""
    acct_rows = [
        "account_id,account_name,industry,country,signup_date,referral_source,plan_tier,seats,is_trial,churn_flag"
    ]
    sub_rows = [
        "subscription_id,account_id,start_date,end_date,plan_tier,seats,mrr_amount,arr_amount,is_trial,upgrade_flag,downgrade_flag,churn_flag,billing_frequency,auto_renew_flag"
    ]
    usage_rows = [
        "usage_id,subscription_id,usage_date,feature_name,usage_count,usage_duration_secs,error_count,is_beta_feature"
    ]
    ticket_rows = [
        "ticket_id,account_id,submitted_at,closed_at,resolution_time_hours,priority,first_response_time_minutes,satisfaction_score,escalation_flag"
    ]
    churn_rows = [
        "churn_event_id,account_id,churn_date,reason_code,refund_amount_usd,preceding_upgrade_flag,preceding_downgrade_flag,is_reactivation,feedback_text"
    ]

    tiers = ("Basic", "Pro", "Enterprise")
    industries = ("FinTech", "EdTech", "DevTools")
    usage_seq = 0
    ticket_seq = 0
    churn_seq = 0

    for idx in range(24):
        acct_id = f"RS-{idx + 1:03d}"
        sub_id = f"SUB-{idx + 1:03d}"
        tier = tiers[idx % 3]
        industry = industries[idx % 3]
        seats = 10 * ((idx % 3) + 1)
        mrr = 500 * ((idx % 3) + 1)
        arr = mrr * 12

        if idx < 5:
            churn_date = f"2024-10-{10 + idx * 3:02d}"
            is_churned = True
        elif idx < 10:
            churn_date = f"2024-11-{10 + (idx - 5) * 5:02d}"
            is_churned = True
        else:
            churn_date = ""
            is_churned = False

        acct_rows.append(
            f"{acct_id},Raven Co {idx + 1},{industry},US,2024-02-{(idx % 20) + 1:02d},organic,{tier},{seats},False,{is_churned}"
        )
        sub_rows.append(
            f"{sub_id},{acct_id},2024-02-01,{churn_date},{tier},{seats},{mrr},{arr},False,False,{is_churned},{is_churned},annual,{not is_churned}"
        )

        for month_day in ("2024-06-15", "2024-07-15", "2024-08-10", "2024-09-01", "2024-09-25", "2024-10-10", "2024-12-31"):
            if churn_date and month_day > churn_date:
                continue
            usage_seq += 1
            count = 3 if is_churned else 14
            usage_rows.append(
                f"U-{usage_seq},{sub_id},{month_day},feature_{(idx % 5) + 1},{count},{count * 45},{1 if is_churned else 0},False"
            )

        if idx % 2 == 0:
            ticket_seq += 1
            prio = "urgent" if is_churned else "low"
            sla = 36.0 if is_churned else 4.0
            ticket_rows.append(
                f"T-{ticket_seq},{acct_id},2024-08-12,2024-08-13 12:00:00,{sla},{prio},60,3.0,{is_churned}"
            )

        if is_churned:
            churn_seq += 1
            churn_rows.append(
                f"C-{churn_seq},{acct_id},{churn_date},pricing,0.0,False,True,False,Switched vendor"
            )

    return {
        RAVENSTACK_URLS["accounts"]: ("\n".join(acct_rows) + "\n").encode("utf-8"),
        RAVENSTACK_URLS["subscriptions"]: ("\n".join(sub_rows) + "\n").encode("utf-8"),
        RAVENSTACK_URLS["feature_usage"]: ("\n".join(usage_rows) + "\n").encode("utf-8"),
        RAVENSTACK_URLS["support_tickets"]: ("\n".join(ticket_rows) + "\n").encode("utf-8"),
        RAVENSTACK_URLS["churn_events"]: ("\n".join(churn_rows) + "\n").encode("utf-8"),
    }


def test_e2e_scrapling_ravenstack_cli_train_score_and_evaluate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify deterministic offline Scrapling RavenStack ingestion, training, scoring, and evaluation."""
    payloads = _build_offline_ravenstack_csv_map()

    class _MockResponse:
        def __init__(self, body: bytes) -> None:
            self.status = 200
            self.body = body
            self.text = body.decode("utf-8")

    class _OfflineFetcher:
        @staticmethod
        def get(url: str, timeout: int = 30, impersonate: str | None = None) -> _MockResponse:
            return _MockResponse(payloads[url])

    monkeypatch.setattr("src.data.scraper.Fetcher", _OfflineFetcher)

    db_path = tmp_path / "ravenstack_e2e.db"
    model_dir = tmp_path / "ravenstack_models"
    report_path = tmp_path / "model_evaluation_report.json"

    assert (
        cli_main(
            [
                "--seed",
                "--source",
                "scrapling",
                "--train",
                "--score",
                "--evaluate",
                "--db-path",
                str(db_path),
                "--model-dir",
                str(model_dir),
                "--model-name",
                "xgb_churn_v1",
                "--n-hpo-trials",
                "0",
                "--report-path",
                str(report_path),
            ]
        )
        == 0
    )

    counts = get_table_counts(db_path)
    assert counts["accounts"] == 24
    assert counts["subscriptions"] == 24
    assert counts["churn_events"] == 10
    assert counts["churn_labels"] > 0
    assert counts["churn_predictions"] == 24
    assert counts["save_plays"] > 0

    panel_df = build_temporal_training_panel(db_path=db_path, observation_days=90)
    assert not panel_df.empty
    assert panel_df[list(CANONICAL_FEATURES)].isna().sum().sum() == 0

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["selected_model"] == "xgb_churn_v1"
    assert report["data_source"] == "scrapling_ravenstack"
    assert "xgboost" in report["model_comparison"]
    assert "logistic_regression" in report["model_comparison"]
    for model_key in ("xgboost", "logistic_regression"):
        m = report["model_comparison"][model_key]
        assert 0.0 <= m["roc_auc"] <= 1.0
        assert 0.0 <= m["pr_auc"] <= 1.0
        assert 0.0 <= m["brier_score"] <= 1.0

    batch_res = run_batch_scoring(
        db_path=db_path,
        model_dir=model_dir,
        model_name="xgb_churn_v1",
        anchor_date=pd.Timestamp("2024-10-18T00:00:00+00:00"),
        write_save_plays=False,
        write_audit_log=False,
    )
    assert batch_res.accounts_scored > 0
    assert not batch_res.predictions.empty
