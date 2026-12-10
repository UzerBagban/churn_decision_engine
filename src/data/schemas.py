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
