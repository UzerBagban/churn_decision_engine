"""FastAPI TestClient tests with _FakeRedisClient for HybridCache."""

from __future__ import annotations

from pathlib import Path
from fastapi.testclient import TestClient
from src.api.app import create_app
from src.api.cache import HybridCache
from src.config import AppConfig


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
    cache.set("k1", {"prob": 0.42}, ttl_seconds=60)
    assert cache.get("k1") == {"prob": 0.42}


def test_api_health_and_predict(tmp_path: Path) -> None:
    cfg = AppConfig(db_path=tmp_path / "api_test.db", redis_url="")
    app = create_app(cfg)
    with TestClient(app) as client:
        health_resp = client.get("/api/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["status"] == "ok"

        pred_resp = client.post(
            "/api/predict",
            json={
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
            },
        )
        assert pred_resp.status_code == 200
        body = pred_resp.json()
        assert body["account_id"] == "acct_0001"
        assert 0.0 <= body["churn_probability"] <= 1.0
