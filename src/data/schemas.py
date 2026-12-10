"""Canonical Pydantic v2 data and feature contracts."""

from __future__ import annotations

from datetime import datetime
from typing import Literal
from pydantic import BaseModel, Field


class AccountRecord(BaseModel):
    """B2B SaaS customer account profile."""

    account_id: str
    company_name: str
    industry: str
    plan_tier: Literal["starter", "growth", "enterprise"]
    arr_usd: float = Field(ge=0.0)
    seats_purchased: int = Field(ge=1)
    tenure_days: int = Field(ge=0)
    created_at: datetime
    status: Literal["active", "churned", "paused"] = "active"


class UsageEventRecord(BaseModel):
    """Product telemetry usage event for an account."""

    event_id: str
    account_id: str
    feature_name: str
    event_time: datetime
    event_date: str
    session_id: str
    active_seats: int = Field(default=1, ge=0)
    api_calls: int = Field(default=1, ge=0)
    login_count: int = Field(default=1, ge=0)
    onboarding_completion_pct: float = Field(default=0.0, ge=0.0, le=1.0)


class SupportTicketRecord(BaseModel):
    """Customer support ticket telemetry record."""

    ticket_id: str
    account_id: str
    created_at: datetime
    resolved_at: datetime | None = None
    severity: Literal["low", "medium", "high", "critical"]
    sla_hours: float = Field(ge=0.0)
    escalated: bool = False
    status: Literal["open", "resolved", "escalated"] = "resolved"


class ChurnLabelRecord(BaseModel):
    """Point-in-time churn outcome label anchored at anchor_date."""

    label_id: str
    account_id: str
    anchor_date: datetime
    horizon_start: datetime
    horizon_end: datetime
    churned: Literal[0, 1]
    cancellation_date: datetime | None = None
    churn_reason: str | None = None


class ChurnPredictionRecord(BaseModel):
    """Persisted model prediction record."""

    prediction_id: str
    account_id: str
    anchor_date: datetime
    churn_probability: float = Field(ge=0.0, le=1.0)
    confidence_score: float = Field(ge=0.0, le=1.0)
    risk_tier: Literal["low", "medium", "high", "critical"]
    model_version: str
    top_shap_drivers: str
    created_at: datetime


class SavePlayRecord(BaseModel):
    """Recommended or dispatched retention save play."""

    play_id: str
    account_id: str
    prediction_id: str
    playbook_name: str
    channel: str
    expected_save_value: float
    counterfactual_json: str | None = None
    status: Literal["recommended", "dispatched", "saved", "churned"] = "recommended"
    created_at: datetime
    updated_at: datetime


class OutreachLogRecord(BaseModel):
    """Outreach execution log linked to a save play."""

    outreach_id: str
    play_id: str | None = None
    account_id: str
    channel: str
    playbook_name: str
    status: Literal["queued", "sent", "delivered", "responded", "failed"] = "queued"
    dispatched_at: datetime
    response_at: datetime | None = None
    metadata_json: str | None = None


class AuditLogRecord(BaseModel):
    """Immutable audit trail entry."""

    audit_id: str
    actor: str
    action: str
    resource_type: str
    resource_id: str
    details_json: str | None = None
    created_at: datetime


class CustomerFeatureVector(BaseModel):
    """Point-in-time feature vector anchored at anchor_date."""

    account_id: str
    anchor_date: datetime
    recency_days: float = Field(ge=0.0)
    frequency_30d: int = Field(ge=0, le=31)
    monetary_arr_usd: float = Field(ge=0.0)
    seat_utilization_pct: float = Field(ge=0.0, le=1.5)
    feature_velocity_7d_vs_30d: float = Field(ge=0.0)
    adoption_breadth_pct: float = Field(ge=0.0, le=1.0)
    support_tickets_30d: int = Field(ge=0)
    avg_ticket_sla_hours: float = Field(ge=0.0)
    onboarding_completion_pct: float = Field(ge=0.0, le=1.0)
    tenure_days: int = Field(ge=0)
    plan_tier: Literal["starter", "growth", "enterprise"]
    industry: str
