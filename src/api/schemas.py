"""Pydantic v2 API request and response contracts."""

from __future__ import annotations

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    """Real-time churn prediction request."""

    account_id: str
    arr_usd: float = Field(ge=0.0)
    recency_days: float = Field(ge=0.0)
    frequency_30d: int = Field(ge=0, le=31)
    seat_utilization_pct: float = Field(ge=0.0, le=1.5)
    feature_velocity_7d_vs_30d: float = Field(ge=0.0)
    adoption_breadth_pct: float = Field(ge=0.0, le=1.0)
    support_tickets_30d: int = Field(ge=0)
    avg_ticket_sla_hours: float = Field(ge=0.0)
    onboarding_completion_pct: float = Field(ge=0.0, le=1.0)


class PredictResponse(BaseModel):
    """Real-time churn prediction response."""

    account_id: str
    churn_probability: float
    confidence_score: float
    risk_tier: str
    recommended_playbook: str
    channel: str
    expected_save_value_usd: float
