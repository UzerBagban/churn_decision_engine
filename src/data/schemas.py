"""Canonical Pydantic v2 data and feature contracts."""

from __future__ import annotations

from datetime import datetime
import math
from typing import Any, Literal
from pydantic import BaseModel, Field, field_validator


def _na_to_none(value: Any) -> Any:
    """Convert NaN/pandas-NA values to None for optional schema fields."""
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if str(type(value).__name__) == "NAType":
        return None
    return value


class AccountRecord(BaseModel):
    """B2B SaaS customer account profile."""

    account_id: str
    company_name: str
    industry: str
    country: str = "US"
    signup_date: str = ""
    referral_source: str = "organic"
    plan_tier: Literal["starter", "growth", "enterprise", "Basic", "Pro", "Enterprise"]
    mrr_usd: float = Field(default=0.0, ge=0.0)
    arr_usd: float = Field(ge=0.0)
    seats_purchased: int = Field(ge=1)
    is_trial: bool = False
    billing_frequency: Literal["monthly", "annual"] = "annual"
    auto_renew_flag: bool = True
    churn_flag: bool = False
    tenure_days: int = Field(ge=0)
    created_at: datetime
    status: Literal["active", "churned", "paused"] = "active"


class SubscriptionRecord(BaseModel):
    """RavenStack subscription contract record."""

    subscription_id: str
    account_id: str
    start_date: str
    end_date: str | None = None
    plan_tier: Literal["starter", "growth", "enterprise", "Basic", "Pro", "Enterprise"]
    seats: int = Field(ge=1)
    mrr_amount: float = Field(ge=0.0)
    arr_amount: float = Field(ge=0.0)
    is_trial: bool = False
    upgrade_flag: bool = False
    downgrade_flag: bool = False
    churn_flag: bool = False
    billing_frequency: Literal["monthly", "annual"] = "monthly"
    auto_renew_flag: bool = True

    @field_validator("end_date", mode="before")
    @classmethod
    def _normalize_end_date(cls, value: Any) -> Any:
        return _na_to_none(value)


class UsageEventRecord(BaseModel):
    """Product telemetry usage event for an account."""

    event_id: str
    account_id: str
    subscription_id: str | None = None
    feature_name: str
    event_time: datetime
    event_date: str
    session_id: str
    usage_count: int = Field(default=1, ge=0)
    usage_duration_secs: int = Field(default=0, ge=0)
    error_count: int = Field(default=0, ge=0)
    is_beta_feature: bool = False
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
    priority: Literal["low", "medium", "high", "urgent"] = "medium"
    severity: Literal["low", "medium", "high", "critical"]
    sla_hours: float = Field(ge=0.0)
    first_response_time_minutes: float = Field(default=0.0, ge=0.0)
    satisfaction_score: float | None = Field(default=None, ge=1.0, le=5.0)
    escalation_flag: bool = False
    escalated: bool = False
    status: Literal["open", "resolved", "escalated"] = "resolved"

    @field_validator("resolved_at", "satisfaction_score", mode="before")
    @classmethod
    def _normalize_optional_ticket_fields(cls, value: Any) -> Any:
        return _na_to_none(value)


class ChurnEventRecord(BaseModel):
    """RavenStack churn event record."""

    churn_event_id: str
    account_id: str
    churn_date: str
    reason_code: str
    refund_amount_usd: float = Field(default=0.0, ge=0.0)
    preceding_upgrade_flag: bool = False
    preceding_downgrade_flag: bool = False
    is_reactivation: bool = False
    feedback_text: str | None = None

    @field_validator("feedback_text", mode="before")
    @classmethod
    def _normalize_feedback_text(cls, value: Any) -> Any:
        return _na_to_none(value)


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

    @field_validator("cancellation_date", "churn_reason", mode="before")
    @classmethod
    def _normalize_optional_label_fields(cls, value: Any) -> Any:
        return _na_to_none(value)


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
