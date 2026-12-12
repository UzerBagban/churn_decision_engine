"""Pydantic v2 API request and response contracts."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field


class ShapDriver(BaseModel):
    """Single local SHAP feature attribution."""

    feature: str
    shap_value: float
    value: float | str


class CounterfactualOption(BaseModel):
    """Single counterfactual recourse option with locked immutable firmographics."""

    churn_probability: float
    changes: dict[str, dict[str, float]]
    values: dict[str, Any]


class PredictRequest(BaseModel):
    """Real-time churn prediction request."""

    model_config = ConfigDict(allow_inf_nan=False)

    account_id: str = Field(min_length=1)
    arr_usd: float = Field(ge=0.0)
    recency_days: float = Field(ge=0.0)
    frequency_30d: int = Field(ge=0, le=31)
    seat_utilization_pct: float = Field(ge=0.0, le=1.5)
    feature_velocity_7d_vs_30d: float = Field(ge=0.0)
    adoption_breadth_pct: float = Field(ge=0.0, le=1.0)
    support_tickets_30d: int = Field(ge=0)
    avg_ticket_sla_hours: float = Field(ge=0.0)
    onboarding_completion_pct: float = Field(ge=0.0, le=1.0)
    tenure_days: int = Field(default=180, ge=0)
    plan_tier: Literal["starter", "growth", "enterprise"] = "growth"
    industry: str = Field(default="devtools", min_length=1)


class PredictResponse(BaseModel):
    """Real-time churn prediction response."""

    account_id: str
    churn_probability: float
    confidence_score: float
    risk_tier: str
    top_shap_drivers: list[ShapDriver] = Field(default_factory=list)
    recommended_playbook: str
    channel: str
    expected_save_value_usd: float
    model_version: str = "heuristic_fallback"
    cached: bool = False


class ExplainRequest(BaseModel):
    """Request for local TreeSHAP attributions and actionable counterfactual recourse."""

    model_config = ConfigDict(allow_inf_nan=False)

    account_id: str = Field(min_length=1)
    arr_usd: float | None = Field(default=None, ge=0.0)
    recency_days: float | None = Field(default=None, ge=0.0)
    frequency_30d: int | None = Field(default=None, ge=0, le=31)
    seat_utilization_pct: float | None = Field(default=None, ge=0.0, le=1.5)
    feature_velocity_7d_vs_30d: float | None = Field(default=None, ge=0.0)
    adoption_breadth_pct: float | None = Field(default=None, ge=0.0, le=1.0)
    support_tickets_30d: int | None = Field(default=None, ge=0)
    avg_ticket_sla_hours: float | None = Field(default=None, ge=0.0)
    onboarding_completion_pct: float | None = Field(default=None, ge=0.0, le=1.0)
    tenure_days: int | None = Field(default=None, ge=0)
    plan_tier: Literal["starter", "growth", "enterprise"] | None = None
    industry: str | None = Field(default=None, min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)
    total_cfs: int = Field(default=2, ge=1, le=5)
    method: Literal["auto", "dice", "perturbation"] = "auto"


class ExplainResponse(BaseModel):
    """Local SHAP attributions and counterfactual recourse recommendations."""

    account_id: str
    churn_probability: float
    risk_tier: str
    model_version: str
    shap_attributions: list[ShapDriver]
    counterfactuals: list[CounterfactualOption]
    target_probability: float
    immutable_features: list[str]
    features_to_vary: list[str]
    backend: str
    recommended_playbook: str
    channel: str
    rationale: str


class CustomerSummary(BaseModel):
    """Account profile enriched with latest prediction and recommended play metadata."""

    account_id: str
    company_name: str
    industry: str
    plan_tier: str
    arr_usd: float
    seats_purchased: int
    tenure_days: int
    status: str
    latest_churn_probability: float | None = None
    latest_confidence_score: float | None = None
    risk_tier: str | None = None
    recommended_playbook: str | None = None
    expected_save_value_usd: float | None = None
    prediction_anchor_date: str | None = None


class CustomersResponse(BaseModel):
    """Paginated customer list response."""

    total: int
    limit: int
    offset: int
    customers: list[CustomerSummary]


class StrategyAccountInput(BaseModel):
    """Account payload for save-play prioritization."""

    model_config = ConfigDict(allow_inf_nan=False)

    account_id: str = Field(min_length=1)
    arr_usd: float | None = Field(default=None, ge=0.0)
    churn_probability: float | None = Field(default=None, ge=0.0, le=1.0)
    risk_tier: Literal["low", "medium", "high", "critical"] | None = None
    top_driver: str | None = None
    recency_days: float | None = Field(default=None, ge=0.0)
    frequency_30d: int | None = Field(default=None, ge=0, le=31)
    seat_utilization_pct: float | None = Field(default=None, ge=0.0, le=1.5)
    feature_velocity_7d_vs_30d: float | None = Field(default=None, ge=0.0)
    adoption_breadth_pct: float | None = Field(default=None, ge=0.0, le=1.0)
    support_tickets_30d: int | None = Field(default=None, ge=0)
    avg_ticket_sla_hours: float | None = Field(default=None, ge=0.0)
    onboarding_completion_pct: float | None = Field(default=None, ge=0.0, le=1.0)
    tenure_days: int | None = Field(default=None, ge=0)
    plan_tier: Literal["starter", "growth", "enterprise"] | None = None
    industry: str | None = None
    counterfactual_changes: dict[str, Any] = Field(default_factory=dict)


class PrioritizeStrategiesRequest(BaseModel):
    """Request to compute and rank retention save plays by Expected Save Value."""

    model_config = ConfigDict(allow_inf_nan=False)

    accounts: list[StrategyAccountInput] | None = None
    save_lift: float | None = Field(default=None, gt=0.0, le=1.0)
    intervention_cost_usd: float | None = Field(default=None, ge=0.0)
    budget_usd: float | None = Field(default=None, ge=0.0)
    max_plays: int | None = Field(default=None, ge=1, le=1000)
    min_expected_save_value: float | None = None
    persist: bool = False
    dispatch: bool = False


class StrategyItem(BaseModel):
    """Single prioritized save play recommendation."""

    account_id: str
    priority_rank: int
    playbook_name: str
    channel: str
    expected_save_value_usd: float
    churn_probability: float
    arr_usd: float
    risk_tier: str
    top_driver: str = ""
    rationale: str = ""
    intervention_cost_usd: float = 250.0
    save_lift: float = 0.35
    roi_multiple: float = 0.0
    status: str = "recommended"
    counterfactual_actions: dict[str, Any] = Field(default_factory=dict)


class StrategiesResponse(BaseModel):
    """Ranked list of retention save strategies."""

    total: int
    total_expected_save_value_usd: float
    total_intervention_cost_usd: float = 0.0
    strategies: list[StrategyItem]


class CacheInvalidateRequest(BaseModel):
    """Cache invalidation criteria."""

    prefix: str | None = None
    account_id: str | None = None
    keys: list[str] | None = None


class CacheInvalidateResponse(BaseModel):
    """Cache invalidation result."""

    status: str = "ok"
    invalidated_count: int
    backend: str


class OutreachDispatchRequest(BaseModel):
    """Request to dispatch retention outreach for an account."""

    account_id: str = Field(min_length=1)
    playbook_name: str = Field(min_length=1)
    channel: str = Field(min_length=1)
    play_id: str | None = None
    message: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class OutreachDispatchResponse(BaseModel):
    """Outreach dispatch receipt."""

    outreach_id: str
    play_id: str | None = None
    account_id: str
    playbook_name: str
    channel: str
    resolved_channels: list[str]
    status: str
    dispatched_at: str
