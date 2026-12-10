"""FastAPI route definitions under /api."""

from __future__ import annotations

from fastapi import APIRouter, Request
from src.api.schemas import PredictRequest, PredictResponse
from src.models.predictor import classify_risk_tier
from src.strategy.save_engine import compute_expected_save_value, select_playbook

router = APIRouter(prefix="/api")


@router.get("/health")
def health(request: Request) -> dict[str, str]:
    """Liveness/readiness health endpoint."""
    cfg = request.app.state.config
    return {"status": "ok", "app": cfg.app_name, "env": cfg.app_env, "db_dialect": cfg.db_dialect}


@router.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest, request: Request) -> PredictResponse:
    """Score an account using loaded model or deterministic heuristic fallback."""
    cache = request.app.state.cache
    cache_key = f"predict:{payload.account_id}"
    cached = cache.get(cache_key)
    if cached is not None:
        return PredictResponse(**cached)

    # Heuristic fallback until trained model artifact is loaded in Phase 2
    risk_signal = (
        0.35 * (1.0 - min(payload.seat_utilization_pct, 1.0))
        + 0.25 * min(payload.recency_days / 60.0, 1.0)
        + 0.20 * (1.0 - payload.onboarding_completion_pct)
        + 0.20 * min(payload.avg_ticket_sla_hours / 48.0, 1.0)
    )
    prob = round(min(max(risk_signal, 0.01), 0.99), 4)
    confidence = round(abs(prob - 0.5) * 2.0, 4)
    tier = classify_risk_tier(prob)
    playbook, channel = select_playbook("seat_utilization_pct", tier)
    esv = compute_expected_save_value(
        prob,
        payload.arr_usd,
        save_lift=request.app.state.config.expected_save_lift,
        intervention_cost_usd=request.app.state.config.intervention_cost_usd,
    )
    result = PredictResponse(
        account_id=payload.account_id,
        churn_probability=prob,
        confidence_score=confidence,
        risk_tier=tier,
        recommended_playbook=playbook,
        channel=channel,
        expected_save_value_usd=esv,
    )
    cache.set(cache_key, result.model_dump(), ttl_seconds=60)
    return result


@router.get("/model-evaluation")
def model_evaluation() -> dict[str, str]:
    """Return status of latest model evaluation artifacts."""
    return {"status": "pending_training", "target_roc_auc": ">0.85", "target_f1": ">0.80"}
