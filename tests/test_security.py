"""Security regression tests from adversarial code review and security audit."""

from __future__ import annotations

from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.api.cache import HybridCache
from src.config import AppConfig
from src.data.db import _build_filtered_query
from src.models.registry import load_model_artifact, save_model_artifact


class _NoFlushRedis:
    def __init__(self) -> None:
        self.flushed = False

    def flushdb(self) -> None:
        self.flushed = True


def test_artifact_sha256_tamper_rejected(tmp_path: Path) -> None:
    model = {"weights": [1, 2, 3]}
    artifact = save_model_artifact(model, tmp_path, "dummy", metadata={"version": "1.0.0"})
    artifact.write_bytes(b"tampered-payload")
    with pytest.raises(ValueError, match="integrity check failed"):
        load_model_artifact(tmp_path, "dummy")


def test_hybrid_cache_invalidate_never_calls_flushdb() -> None:
    redis_stub = _NoFlushRedis()
    cache = HybridCache(redis_client=redis_stub)
    cache.invalidate(prefix=None)
    assert redis_stub.flushed is False


def test_db_filtered_query_rejects_invalid_identifiers() -> None:
    with pytest.raises(ValueError, match="Unsupported table"):
        _build_filtered_query("users; DROP TABLE accounts", [], "account_id")
    with pytest.raises(ValueError, match="Unsupported operator"):
        _build_filtered_query("accounts", [("status", "LIKE; --", "active")], "account_id")
    with pytest.raises(ValueError, match="Invalid column"):
        _build_filtered_query("accounts", [("status; --", "=", "active")], "account_id")


def test_api_auth_key_and_nan_rejection(tmp_path: Path) -> None:
    cfg = AppConfig(db_path=tmp_path / "sec_test.db", api_auth_key="top-secret-key")
    app = create_app(cfg)
    with TestClient(app) as client:
        unauth = client.post("/api/cache/invalidate", json={})
        assert unauth.status_code == 401

        auth = client.post(
            "/api/cache/invalidate",
            json={},
            headers={"X-API-Key": "top-secret-key"},
        )
        assert auth.status_code == 200

        nan_resp = client.post(
            "/api/predict",
            content='{"account_id":"a1","arr_usd":NaN,"recency_days":1,"frequency_30d":1,"seat_utilization_pct":0.5,"feature_velocity_7d_vs_30d":1.0,"adoption_breadth_pct":0.5,"support_tickets_30d":1,"avg_ticket_sla_hours":4.0,"onboarding_completion_pct":0.8}',
            headers={"Content-Type": "application/json"},
        )
        assert nan_resp.status_code == 422


def test_production_requires_api_auth_key(tmp_path: Path) -> None:
    cfg = AppConfig(db_path=tmp_path / "prod_sec.db", app_env="production", api_auth_key="")
    app = create_app(cfg)
    with TestClient(app) as client:
        resp = client.post("/api/cache/invalidate", json={})
        assert resp.status_code == 503


def test_ssrf_and_email_header_injection_blocked() -> None:
    from src.data.scraper import _validate_dataset_url
    from src.strategy.outreach import send_email_outreach, send_webhook_outreach

    with pytest.raises(ValueError, match="https://"):
        _validate_dataset_url("http://169.254.169.254/latest/meta-data/")
    with pytest.raises(ValueError, match="Blocked"):
        _validate_dataset_url("https://127.0.0.1/data.csv")

    wh_res = send_webhook_outreach(
        "webhook",
        "acct_1",
        "Playbook",
        {},
        live=True,
        webhook_url="http://169.254.169.254/hook",
    )
    assert wh_res["status"] == "failed"

    em_res = send_email_outreach(
        "acct_1",
        "Playbook\r\nBcc: evil@attacker.com",
        {},
        email_to="victim@example.com, extra@attacker.com",
        smtp_host="smtp.example.com",
        live=True,
    )
    assert em_res["status"] == "failed"
