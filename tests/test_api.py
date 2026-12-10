"""FastAPI TestClient and CLI tests covering model serving, TreeSHAP, counterfactuals, strategy, and cache."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from src.api.app import create_app
from src.api.cache import HybridCache
from src.config import AppConfig
from src.data.db import get_table_counts
from src.data.generator import seed_sqlite_database
from src.explainability.counterfactuals import IMMUTABLE_FEATURES
from src.main import main as cli_main


class _FakeRedisClient:
    def __init__(self) -> None:
        self.data: dict[str, str] = {}

    def get(self, key: str) -> str | None:
        return self.data.get(key)

    def set(self, key: str, value: str, ex: int | None = None) -> None:
        self.data[key] = value


def test_hybrid_cache_with_fake_redis() -> None:
    fake = _FakeRedisClient()
    cache = HybridCache(redis_client=fake)
    cache.set("predict:acct_1:abc", {"prob": 0.42}, ttl_seconds=60)
    cache.set("predict:acct_2:def", {"prob": 0.12}, ttl_seconds=60)
    assert cache.get("predict:acct_1:abc") == {"prob": 0.42}
    assert cache.backend == "redis"

    removed_prefix = cache.invalidate(prefix="predict:acct_1:")
    assert removed_prefix == 1
    assert cache.get("predict:acct_1:abc") is None
    assert cache.get("predict:acct_2:def") == {"prob": 0.12}

    removed_all = cache.invalidate()
    assert removed_all == 1
    assert cache.get("predict:acct_2:def") is None


def test_api_heuristic_fallback_health_predict_explain_eval(tmp_path: Path) -> None:
    cfg = AppConfig(
        db_path=tmp_path / "api_test.db",
        model_dir=tmp_path / "empty_models",
        redis_url="",
    )
    app = create_app(cfg)
    with TestClient(app) as client:
        health_resp = client.get("/api/health")
        assert health_resp.status_code == 200
        health_body = health_resp.json()
        assert health_body["status"] == "ok"
        assert health_body["model_loaded"] is False
        assert health_body["model_mode"] == "heuristic_fallback"

        eval_resp = client.get("/api/model-evaluation")
        assert eval_resp.status_code == 200
        assert eval_resp.json()["status"] == "pending_training"

        payload = {
            "account_id": "acct_0001",
            "arr_usd": 24000.0,
            "recency_days": 12.0,
            "frequency_30d": 15,
            "seat_utilization_pct": 0.45,
            "feature_velocity_7d_vs_30d": 0.85,
            "adoption_breadth_pct": 0.5,
            "support_tickets_30d": 2,
            "avg_ticket_sla_hours": 6.0,
            "onboarding_completion_pct": 0.75,
        }
        pred_resp = client.post("/api/predict", json=payload)
        assert pred_resp.status_code == 200
        body = pred_resp.json()
        assert body["account_id"] == "acct_0001"
        assert 0.0 <= body["churn_probability"] <= 1.0
        assert body["cached"] is False
        assert len(body["top_shap_drivers"]) >= 1

        # Second call hits HybridCache
        pred_cached = client.post("/api/predict", json=payload)
        assert pred_cached.status_code == 200
        assert pred_cached.json()["cached"] is True

        # Invalidate cache for acct_0001
        inv_resp = client.post("/api/cache/invalidate", json={"account_id": "acct_0001"})
        assert inv_resp.status_code == 200
        assert inv_resp.json()["invalidated_count"] == 1

        pred_after_inv = client.post("/api/predict", json=payload)
        assert pred_after_inv.status_code == 200
        assert pred_after_inv.json()["cached"] is False

        # Explain in heuristic fallback locks immutable features
        explain_resp = client.post(
            "/api/explain",
            json={
                **payload,
                "seat_utilization_pct": 0.2,
                "onboarding_completion_pct": 0.3,
                "avg_ticket_sla_hours": 24.0,
            },
        )
        assert explain_resp.status_code == 200
        exp_body = explain_resp.json()
        assert exp_body["backend"] == "heuristic_fallback"
        for imm in IMMUTABLE_FEATURES:
            assert imm in exp_body["immutable_features"]
            assert imm not in exp_body["features_to_vary"]


def test_cli_train_score_evaluate_and_full_api_with_trained_model(tmp_path: Path) -> None:
    db_path = tmp_path / "churn_e2e.db"
    model_dir = tmp_path / "models"

    # 1. CLI --seed, --train, --score, --evaluate
    assert cli_main(["--seed", "--db-path", str(db_path), "--n-accounts", "160", "--n-days", "110"]) == 0
    assert get_table_counts(db_path)["accounts"] == 160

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
            ]
        )
        == 0
    )
    assert (model_dir / "xgb_churn_v1.joblib").exists()
    assert (model_dir / "xgb_churn_v1.meta.json").exists()

    assert cli_main(["--score", "--db-path", str(db_path), "--model-dir", str(model_dir)]) == 0
    counts_after_score = get_table_counts(db_path)
    assert counts_after_score["churn_predictions"] == 160
    assert counts_after_score["save_plays"] > 0

    assert cli_main(["--evaluate", "--db-path", str(db_path), "--model-dir", str(model_dir)]) == 0

    # 2. FastAPI app loaded with trained model + TreeSHAP + seeded SQLite DB
    cfg = AppConfig(db_path=db_path, model_dir=model_dir, redis_url="")
    app = create_app(cfg)
    with TestClient(app) as client:
        health = client.get("/api/health").json()
        assert health["model_loaded"] is True
        assert health["model_mode"] == "trained"
        assert health["explainer_ready"] is True

        eval_data = client.get("/api/model-evaluation").json()
        assert eval_data["status"] == "evaluated"
        assert eval_data["model_name"] == "xgb_churn_v1"
        assert eval_data["roc_auc"] > 0.85

        # List and filter customers
        cust_resp = client.get("/api/customers", params={"plan_tier": "enterprise", "limit": 10})
        assert cust_resp.status_code == 200
        cust_body = cust_resp.json()
        assert cust_body["total"] >= 1
        assert len(cust_body["customers"]) <= 10
        assert all(c["plan_tier"] == "enterprise" for c in cust_body["customers"])
        assert cust_body["customers"][0]["latest_churn_probability"] is not None

        first_id = cust_body["customers"][0]["account_id"]
        single_cust = client.get(f"/api/customers/{first_id}")
        assert single_cust.status_code == 200
        assert single_cust.json()["account_id"] == first_id

        # Trained predict with TreeSHAP drivers
        high_risk_payload = {
            "account_id": first_id,
            "arr_usd": 85000.0,
            "recency_days": 52.0,
            "frequency_30d": 2,
            "seat_utilization_pct": 0.18,
            "feature_velocity_7d_vs_30d": 0.25,
            "adoption_breadth_pct": 0.2,
            "support_tickets_30d": 7,
            "avg_ticket_sla_hours": 38.0,
            "onboarding_completion_pct": 0.35,
            "tenure_days": 410,
            "plan_tier": "enterprise",
            "industry": "fintech",
        }
        pred_resp = client.post("/api/predict", json=high_risk_payload)
        assert pred_resp.status_code == 200
        pred_body = pred_resp.json()
        assert pred_body["model_version"].startswith("xgb_churn_v1:")
        assert len(pred_body["top_shap_drivers"]) == 5
        assert pred_body["expected_save_value_usd"] > 0.0

        # Trained /api/explain with DB lookup by account_id only + immutable locks
        explain_db_resp = client.post(
            "/api/explain",
            json={"account_id": first_id, "top_k": 5, "total_cfs": 2, "method": "perturbation"},
        )
        assert explain_db_resp.status_code == 200
        exp_db = explain_db_resp.json()
        assert len(exp_db["shap_attributions"]) == 5
        assert len(exp_db["counterfactuals"]) >= 1
        for imm in IMMUTABLE_FEATURES:
            assert imm in exp_db["immutable_features"]
            assert imm not in exp_db["features_to_vary"]

        # Direct feature /api/explain verifies exact immutable values stay locked
        explain_direct = client.post(
            "/api/explain",
            json={**high_risk_payload, "top_k": 4, "total_cfs": 1, "method": "perturbation"},
        )
        assert explain_direct.status_code == 200
        exp_dir = explain_direct.json()
        cf_vals = exp_dir["counterfactuals"][0]["values"]
        assert cf_vals["monetary_arr_usd"] == 85000.0
        assert cf_vals["tenure_days"] == 410
        assert cf_vals["plan_tier"] == "enterprise"
        assert cf_vals["industry"] == "fintech"

        # GET /api/strategies returns persisted ranked plays
        strat_get = client.get("/api/strategies", params={"limit": 15})
        assert strat_get.status_code == 200
        strat_body = strat_get.json()
        assert strat_body["total"] >= 1
        esvs = [s["expected_save_value_usd"] for s in strat_body["strategies"]]
        assert esvs == sorted(esvs, reverse=True)

        # POST /api/strategies/prioritize with custom accounts + budget cap
        prio_resp = client.post(
            "/api/strategies/prioritize",
            json={
                "accounts": [
                    {
                        "account_id": first_id,
                        "arr_usd": 90000.0,
                        "churn_probability": 0.85,
                        "top_driver": "seat_utilization_pct",
                    },
                    {
                        "account_id": "acct_small",
                        "arr_usd": 4000.0,
                        "churn_probability": 0.50,
                        "top_driver": "recency_days",
                    },
                ],
                "budget_usd": 300.0,
                "min_expected_save_value": 0.0,
            },
        )
        assert prio_resp.status_code == 200
        prio_body = prio_resp.json()
        assert prio_body["total"] == 1
        assert prio_body["strategies"][0]["account_id"] == first_id


def test_api_error_handling_422_and_404(tmp_path: Path) -> None:
    db_path = tmp_path / "errors.db"
    seed_sqlite_database(db_path, n_accounts=5, n_days=95, seed=3)
    cfg = AppConfig(db_path=db_path, model_dir=tmp_path / "no_models", redis_url="")
    app = create_app(cfg)
    with TestClient(app) as client:
        # 422 validation errors
        bad_predict = client.post(
            "/api/predict",
            json={
                "account_id": "acct_0000",
                "arr_usd": -100.0,
                "recency_days": 5.0,
                "frequency_30d": 10,
                "seat_utilization_pct": 2.5,
                "feature_velocity_7d_vs_30d": 1.0,
                "adoption_breadth_pct": 0.5,
                "support_tickets_30d": 1,
                "avg_ticket_sla_hours": 4.0,
                "onboarding_completion_pct": 0.8,
            },
        )
        assert bad_predict.status_code == 422

        bad_explain = client.post("/api/explain", json={"account_id": "acct_0000", "top_k": 0})
        assert bad_explain.status_code == 422

        # 404 unknown account errors
        missing_customer = client.get("/api/customers/acct_does_not_exist")
        assert missing_customer.status_code == 404

        missing_explain = client.post("/api/explain", json={"account_id": "acct_does_not_exist"})
        assert missing_explain.status_code == 404

        missing_outreach = client.post(
            "/api/outreach/dispatch",
            json={
                "account_id": "acct_does_not_exist",
                "playbook_name": "Executive Sponsor Outreach",
                "channel": "email",
            },
        )
        assert missing_outreach.status_code == 404
